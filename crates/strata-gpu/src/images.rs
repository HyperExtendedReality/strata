//! Images, samplers and the descriptor set compute and graphics shaders
//! index. Set 0 has one array per image class (a SPIR-V image type fixes its
//! dimensionality), all `IMAGE_ARRAY_LEN` long and indexed by the same slot:
//!
//! | binding | contents |
//! | --- | --- |
//! | 0 | sampled 2D |
//! | 1 | samplers |
//! | 2 | storage 2D |
//! | 3 | sampled 3D |
//! | 4 | sampled cube |
//! | 5 | sampled 2D array |
//! | 6 | storage 3D |
//! | 7 | storage 2D array |
//!
//! Images live in `GENERAL` layout once created, valid for sampling, storage
//! writes, attachments and copies alike; every use is a whole synchronous
//! submission, so barriers are full-image and coarse.

use crate::memcount::Counted as _;
#[allow(unused_imports)]
use crate::upload_arena::Staging;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use strata_shader::descriptor::{Clamp, Filter, SamplerDescriptor};
use strata_shader::resource::ImageDim;

use crate::context::GpuError;
use crate::runner::ComputeRunner;

/// Slots per binding of the global descriptor set.
pub const IMAGE_SLOTS: usize = strata_shader::spirv::IMAGE_ARRAY_LEN as usize;

/// What kind of Vulkan image to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageShape {
    /// 2D with `layers` array layers (1 for a plain 2D image).
    D2 { layers: u32 },
    /// 3D with `depth` slices.
    D3 { depth: u32 },
    /// `cubes` cubes (6 layers each), cube-compatible.
    Cube { cubes: u32 },
}

impl ImageShape {
    /// Array layers of the Vulkan image.
    pub fn layers(self) -> u32 {
        match self {
            ImageShape::D2 { layers } => layers.max(1),
            ImageShape::D3 { .. } => 1,
            ImageShape::Cube { cubes } => cubes.max(1) * 6,
        }
    }

    /// Depth of the Vulkan image's extent.
    pub fn depth(self) -> u32 {
        match self {
            ImageShape::D3 { depth } => depth.max(1),
            _ => 1,
        }
    }

    /// Slices a level holds (layers, or 3D slices): what upload data repeats.
    pub fn slices(self) -> u32 {
        self.layers() * self.depth()
    }
}

/// Validates that a requested `VkImageView` subresource range lies strictly
/// within the backing image's mip levels, array layers, and (for 3D views)
/// depth slices. Rejecting out-of-bounds views before `vkCreateImageView`
/// prevents GPU MMU page faults from malformed guest descriptors.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn in_image_bounds(
    image_mips: u32,
    image_layers: u32,
    image_depth: u32,
    view_type: vk::ImageViewType,
    base_mip: u32,
    level_count: u32,
    base_layer: u32,
    layer_count: u32,
) -> bool {
    in_image_bounds_3d(
        image_mips,
        image_layers,
        image_depth,
        view_type,
        base_mip,
        level_count,
        base_layer,
        layer_count,
        0,
        if view_type == vk::ImageViewType::TYPE_3D {
            (image_depth >> base_mip.min(31)).max(1)
        } else {
            0
        },
    )
}

/// Validates mip, array-layer, and optional 3D slice ranges for a `VkImageView`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn in_image_bounds_3d(
    image_mips: u32,
    image_layers: u32,
    image_depth: u32,
    view_type: vk::ImageViewType,
    base_mip: u32,
    level_count: u32,
    base_layer: u32,
    layer_count: u32,
    first_slice: u32,
    slice_count: u32,
) -> bool {
    if image_mips == 0 || image_layers == 0 || image_depth == 0 {
        return false;
    }
    if level_count == 0 || layer_count == 0 {
        return false;
    }
    let Some(mip_end) = base_mip.checked_add(level_count) else {
        return false;
    };
    if mip_end > image_mips {
        return false;
    }
    let Some(layer_end) = base_layer.checked_add(layer_count) else {
        return false;
    };
    if layer_end > image_layers {
        return false;
    }
    match view_type {
        vk::ImageViewType::TYPE_3D => {
            if image_layers != 1 || base_layer != 0 || layer_count != 1 {
                return false;
            }
            let mip_depth = (image_depth >> base_mip.min(31)).max(1);
            if slice_count > 0 {
                let Some(slice_end) = first_slice.checked_add(slice_count) else {
                    return false;
                };
                if slice_end > mip_depth {
                    return false;
                }
            }
            true
        }
        vk::ImageViewType::CUBE => layer_count == 6,
        vk::ImageViewType::CUBE_ARRAY => layer_count >= 6 && layer_count.is_multiple_of(6),
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D => layer_count == 1,
        _ => true,
    }
}

/// Rate-limited warning counter for rejected out-of-bounds image views.
static OOB_IMAGE_VIEW_WARNINGS: AtomicU64 = AtomicU64::new(0);

/// Records an out-of-bounds image-view rejection and emits a rate-limited
/// warning (first 8 occurrences, then every 1024th).
pub fn warn_oob_image_view(
    view_type: vk::ImageViewType,
    base_mip: u32,
    level_count: u32,
    image_mips: u32,
    base_layer: u32,
    layer_count: u32,
    image_layers: u32,
    image_depth: u32,
) -> u64 {
    let count = OOB_IMAGE_VIEW_WARNINGS.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 8 || count.is_multiple_of(1024) {
        eprintln!(
            "strata-gpu: rejected OOB VkImageView #{count} ({view_type:?}: mips {base_mip}+{level_count}/{image_mips}, layers {base_layer}+{layer_count}/{image_layers}, depth {image_depth})"
        );
    }
    count
}

/// Validates a `VkImageView` subresource range (including 3D slice ranges) against
/// image extents, emitting a rate-limited warning and returning `Err` on OOB so
/// `VK_NULL_HANDLE` is never stored into a live `GpuImage` view slot.
#[allow(clippy::too_many_arguments)]
pub fn validate_image_view_bounds(
    image_mips: u32,
    image_layers: u32,
    image_depth: u32,
    view_type: vk::ImageViewType,
    range: vk::ImageSubresourceRange,
    first_slice: u32,
    slice_count: u32,
) -> Result<(), vk::Result> {
    if in_image_bounds_3d(
        image_mips,
        image_layers,
        image_depth,
        view_type,
        range.base_mip_level,
        range.level_count,
        range.base_array_layer,
        range.layer_count,
        first_slice,
        slice_count,
    ) {
        Ok(())
    } else {
        warn_oob_image_view(
            view_type,
            range.base_mip_level,
            range.level_count,
            image_mips,
            range.base_array_layer,
            range.layer_count,
            image_layers,
            image_depth,
        );
        Err(vk::Result::ERROR_VALIDATION_FAILED_EXT)
    }
}

/// Everything [`ComputeRunner::create_image`] needs.
#[derive(Debug, Clone, Copy)]
pub struct ImageSpec {
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub shape: ImageShape,
    pub mips: u32,
    /// Created with `STORAGE` usage (views are then identity-swizzled).
    pub storage: bool,
    pub components: vk::ComponentMapping,
}

/// Normalized key for recycling same-description [`GpuImage`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ImageSpareKey {
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub shape: ImageShape,
    pub mips: u32,
    pub storage: bool,
    pub components: [u32; 4],
}

impl ImageSpareKey {
    pub(crate) fn from_spec(spec: &ImageSpec) -> Self {
        let shape = match spec.shape {
            ImageShape::D2 { layers } => ImageShape::D2 {
                layers: layers.max(1),
            },
            ImageShape::D3 { depth } => ImageShape::D3 {
                depth: depth.max(1),
            },
            ImageShape::Cube { cubes } => ImageShape::Cube {
                cubes: cubes.max(1),
            },
        };
        let max_mips = 32
            - spec
                .width
                .max(spec.height)
                .max(shape.depth())
                .leading_zeros();
        let mips = spec.mips.clamp(1, max_mips.max(1));
        let c = if spec.storage {
            vk::ComponentMapping::default()
        } else {
            spec.components
        };
        Self {
            format: spec.format,
            width: spec.width,
            height: spec.height,
            shape,
            mips,
            storage: spec.storage,
            components: [
                c.r.as_raw() as u32,
                c.g.as_raw() as u32,
                c.b.as_raw() as u32,
                c.a.as_raw() as u32,
            ],
        }
    }

    pub(crate) fn from_image(img: &GpuImage) -> Self {
        let shape = match img.shape {
            ImageShape::D2 { layers } => ImageShape::D2 {
                layers: layers.max(1),
            },
            ImageShape::D3 { depth } => ImageShape::D3 {
                depth: depth.max(1),
            },
            ImageShape::Cube { cubes } => ImageShape::Cube {
                cubes: cubes.max(1),
            },
        };
        let c = img.components;
        Self {
            format: img.format,
            width: img.width,
            height: img.height,
            shape,
            mips: img.mips,
            storage: img.storage,
            components: [
                c.r.as_raw() as u32,
                c.g.as_raw() as u32,
                c.b.as_raw() as u32,
                c.a.as_raw() as u32,
            ],
        }
    }
}

/// Conservative byte estimate for image-spare LRU accounting.
pub(crate) fn estimate_image_bytes(
    format: vk::Format,
    width: u32,
    height: u32,
    shape: ImageShape,
    mips: u32,
) -> u64 {
    let elem = element_bytes(format).max(1) as u64;
    let compressed = crate::texture::is_block_compressed(format);
    let layers = shape.layers() as u64;
    let mut total = 0u64;
    for level in 0..mips.max(1) {
        let w = (width >> level.min(31)).max(1) as u64;
        let h = (height >> level.min(31)).max(1) as u64;
        let d = (shape.depth() >> level.min(31)).max(1) as u64;
        let (bx, by) = if compressed {
            (w.div_ceil(4), h.div_ceil(4))
        } else {
            (w, h)
        };
        let level_bytes = bx
            .saturating_mul(by)
            .saturating_mul(d)
            .saturating_mul(layers)
            .saturating_mul(elem);
        total = total.saturating_add(level_bytes);
    }
    total.max(4096)
}

pub(crate) const DEFAULT_IMAGE_SPARES_MB: u64 = 128;
pub(crate) const DEFAULT_IMAGE_SPARES_TTL: std::time::Duration = std::time::Duration::from_secs(5);
pub(crate) const DEFAULT_IMAGE_SPARES_MAX_ENTRIES: usize = 256;

pub(crate) fn image_spares_cap_bytes() -> u64 {
    image_spares_cap_bytes_from(|k| crate::envx::var(k).ok())
}

pub(crate) fn image_spares_cap_bytes_from<F: Fn(&str) -> Option<String>>(get: F) -> u64 {
    let mb = match get("STRATA_IMAGE_SPARES_MB") {
        Some(v) => v.trim().parse::<u64>().unwrap_or(DEFAULT_IMAGE_SPARES_MB),
        None => DEFAULT_IMAGE_SPARES_MB,
    };
    mb.saturating_mul(1024 * 1024)
}

struct SpareEntry<T> {
    item: T,
    bytes: u64,
    returned_at: std::time::Instant,
    seq: u64,
}

/// Bounded LRU + TTL pool of idle resources keyed by [`ImageSpareKey`].
pub(crate) struct Spares<T> {
    cap_bytes: u64,
    ttl: std::time::Duration,
    max_entries: usize,
    used_bytes: u64,
    count: usize,
    next_seq: u64,
    buckets: std::collections::HashMap<ImageSpareKey, std::collections::VecDeque<SpareEntry<T>>>,
}

pub(crate) type ImageSpares = Spares<GpuImage>;

impl<T> Default for Spares<T> {
    fn default() -> Self {
        Self::new(
            image_spares_cap_bytes(),
            DEFAULT_IMAGE_SPARES_TTL,
            DEFAULT_IMAGE_SPARES_MAX_ENTRIES,
        )
    }
}

impl<T> Spares<T> {
    pub(crate) fn new(cap_bytes: u64, ttl: std::time::Duration, max_entries: usize) -> Self {
        Self {
            cap_bytes,
            ttl,
            max_entries,
            used_bytes: 0,
            count: 0,
            next_seq: 0,
            buckets: std::collections::HashMap::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    pub(crate) fn drain_expired(&mut self, now: std::time::Instant) -> Vec<T> {
        let mut evicted = Vec::new();
        let ttl = self.ttl;
        self.buckets.retain(|_, q| {
            while let Some(front) = q.front() {
                if now.saturating_duration_since(front.returned_at) >= ttl {
                    if let Some(e) = q.pop_front() {
                        self.used_bytes = self.used_bytes.saturating_sub(e.bytes);
                        self.count = self.count.saturating_sub(1);
                        evicted.push(e.item);
                    }
                } else {
                    break;
                }
            }
            !q.is_empty()
        });
        evicted
    }

    pub(crate) fn drain_all(&mut self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.count);
        for (_, mut q) in self.buckets.drain() {
            while let Some(e) = q.pop_front() {
                out.push(e.item);
            }
        }
        self.used_bytes = 0;
        self.count = 0;
        out
    }

    pub(crate) fn take(
        &mut self,
        key: &ImageSpareKey,
        now: std::time::Instant,
    ) -> (Option<T>, Vec<T>) {
        let mut expired = Vec::new();
        let mut found = None;
        let ttl = self.ttl;
        let mut remove_bucket = false;
        if let Some(q) = self.buckets.get_mut(key) {
            while let Some(front) = q.front() {
                if now.saturating_duration_since(front.returned_at) >= ttl {
                    if let Some(e) = q.pop_front() {
                        self.used_bytes = self.used_bytes.saturating_sub(e.bytes);
                        self.count = self.count.saturating_sub(1);
                        expired.push(e.item);
                    }
                } else {
                    break;
                }
            }
            if let Some(e) = q.pop_back() {
                self.used_bytes = self.used_bytes.saturating_sub(e.bytes);
                self.count = self.count.saturating_sub(1);
                found = Some(e.item);
            }
            remove_bucket = q.is_empty();
        }
        if remove_bucket {
            self.buckets.remove(key);
        }
        (found, expired)
    }

    pub(crate) fn put(
        &mut self,
        key: ImageSpareKey,
        item: T,
        bytes: u64,
        now: std::time::Instant,
    ) -> Vec<T> {
        if self.cap_bytes == 0 || self.max_entries == 0 || bytes > self.cap_bytes {
            return vec![item];
        }
        let mut evicted = self.drain_expired(now);
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        self.buckets.entry(key).or_default().push_back(SpareEntry {
            item,
            bytes,
            returned_at: now,
            seq,
        });
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.count = self.count.saturating_add(1);
        while self.used_bytes > self.cap_bytes || self.count > self.max_entries {
            let oldest_key = self
                .buckets
                .iter()
                .filter_map(|(k, q)| q.front().map(|e| (*k, e.seq)))
                .min_by_key(|&(_, s)| s)
                .map(|(k, _)| k);
            let Some(k) = oldest_key else {
                break;
            };
            let mut empty = false;
            if let Some(q) = self.buckets.get_mut(&k) {
                if let Some(e) = q.pop_front() {
                    self.used_bytes = self.used_bytes.saturating_sub(e.bytes);
                    self.count = self.count.saturating_sub(1);
                    evicted.push(e.item);
                }
                empty = q.is_empty();
            }
            if empty {
                self.buckets.remove(&k);
            }
        }
        evicted
    }
}

/// A device-local image and views of it for every class it can be read as.
pub struct GpuImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    /// The view of the image's own class (2D, 2D array, 3D or cube).
    pub view: vk::ImageView,
    pub(crate) depth_stencil_attachment_view: Option<vk::ImageView>,
    /// Additional views: `[2D (layer 0), 2D array (all layers)]`, where the
    /// image allows them (not 3D). A 2D array that is its own array view
    /// keeps a cube (array) view in the second slot when
    /// [`cube_viewable`] (the title binds such arrays as cubes).
    pub alt_views: [Option<vk::ImageView>; 2],
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub shape: ImageShape,
    pub mips: u32,
    /// Created with `STORAGE` usage (and identity views).
    pub storage: bool,
    /// Its place in memory it shares with others (`memory` is null then).
    pub pooled_slot: Option<crate::image_heap::HeapSlot>,
    /// The swizzle of the sampled views.
    pub components: vk::ComponentMapping,
    /// The other encoding of the same texels ([`srgb_twin_format`]) the
    /// image may be viewed as (created `MUTABLE_FORMAT`).
    pub twin_format: Option<vk::Format>,
    /// Sampled views in [`Self::twin_format`], made on first need: the
    /// same image and memory (owned by this one), only the views its own.
    pub twin: Option<Box<GpuImage>>,
    /// Sampled views of this image in another descriptor's swizzle (and
    /// format: this one's or [`Self::twin_format`]), made on first need: a T#
    /// that samples a render target or UAV reads it through its own `dst_sel`,
    /// not the writer's identity mapping (the glyph atlas: R8 with alpha =
    /// red).
    pub swizzled: Option<Box<GpuImage>>,
    /// Storage views of a block-compressed image in the uncompressed format of its blocks (`[2D
    /// (layer 0), 2D array]` of level 0), one element a 4x4 block: `BLOCK_TEXEL_VIEW_COMPATIBLE`
    /// storage images.
    pub block_views: [Option<vk::ImageView>; 2],
    /// `R64_UINT` storage views (`[2D (layer 0), 2D array]` of level 0) of
    /// an image of two 32-bit channels: 64-bit image atomics need them.
    pub atomic_views: [Option<vk::ImageView>; 2],
}

/// The uncompressed format a block of `format` is stored to as (`R32G32_UINT`
/// for 8-byte blocks, `R32G32B32A32_UINT` for 16-byte ones).
pub fn block_storage_format(format: vk::Format) -> Option<vk::Format> {
    if !crate::texture::is_block_compressed(format) {
        return None;
    }
    match element_bytes(format) {
        8 => Some(vk::Format::R32G32_UINT),
        16 => Some(vk::Format::R32G32B32A32_UINT),
        _ => None,
    }
}

impl GpuImage {
    /// The storage view of a block-compressed image for `dim` (its blocks
    /// as uncompressed elements), if it has one.
    pub fn block_view_for(&self, dim: ImageDim) -> Option<vk::ImageView> {
        match dim {
            ImageDim::D2 => self.block_views[0],
            ImageDim::D2Array => self.block_views[1],
            _ => None,
        }
    }

    /// The `R64_UINT` view for a 64-bit atomic of class `dim`, if it has one.
    pub fn atomic_view_for(&self, dim: ImageDim) -> Option<vk::ImageView> {
        match dim {
            ImageDim::D2 => self.atomic_views[0],
            ImageDim::D2Array => self.atomic_views[1],
            _ => None,
        }
    }

    /// The view to bind for an instruction of class `dim`, if this image
    /// can be seen that way.
    pub fn view_for(&self, dim: ImageDim) -> Option<vk::ImageView> {
        match (self.shape, dim) {
            (ImageShape::D3 { .. }, ImageDim::D3) => Some(self.view),
            (ImageShape::D3 { .. }, ImageDim::D2) => self.alt_views[0],
            (ImageShape::D3 { .. }, ImageDim::D2Array) => self.alt_views[1],
            (ImageShape::D3 { .. }, _) => None,
            (ImageShape::Cube { .. }, ImageDim::Cube) => Some(self.view),
            (ImageShape::D2 { layers }, ImageDim::Cube) if layers > 1 => self.alt_views[1],
            (_, ImageDim::Cube) => None,
            (_, ImageDim::D3) => None,
            (ImageShape::D2 { layers }, ImageDim::D2) if layers <= 1 => Some(self.view),
            (ImageShape::D2 { layers }, ImageDim::D2Array) if layers > 1 => Some(self.view),
            (_, ImageDim::D2) => self.alt_views[0],
            (_, ImageDim::D2Array) => self.alt_views[1],
        }
    }

    /// Bytes of tightly packed texels (or blocks) of every level and slice.
    pub fn tight_bytes(&self, bytes_per_element: usize, block: u32) -> usize {
        (0..self.mips)
            .map(|m| {
                let (w, h) = level_extent(self.width, self.height, m);
                w.div_ceil(block) as usize
                    * h.div_ceil(block) as usize
                    * bytes_per_element
                    * self.level_slices(m) as usize
            })
            .sum()
    }

    /// Slices of level `m` (3D images halve their depth per level).
    pub fn level_slices(&self, m: u32) -> u32 {
        match self.shape {
            ImageShape::D3 { depth } => depth.checked_shr(m).unwrap_or(0).max(1),
            s => s.layers(),
        }
    }
}

/// Whether a 2D array of `layers` can also be bound as a cube (array): square,
/// six faces per cube. Such images are made `CUBE_COMPATIBLE`; D3D12 lets a
/// title view any such Texture2DArray as a TextureCube.
pub fn cube_viewable(width: u32, height: u32, layers: u32) -> bool {
    width == height && layers >= 6 && layers % 6 == 0
}

/// Sampled cubes are declared arrayed by the translator, a single one too.
const CUBE_VIEW: vk::ImageViewType = vk::ImageViewType::CUBE_ARRAY;

/// `(width, height)` of level `m`, at least 1×1.
pub fn level_extent(width: u32, height: u32, m: u32) -> (u32, u32) {
    (
        width.checked_shr(m).unwrap_or(0).max(1),
        height.checked_shr(m).unwrap_or(0).max(1),
    )
}

/// What a dispatch or draw binds, by slot; `None` slots get a default image
/// of the right class.
#[derive(Default, Clone)]
pub struct ImageBindings {
    pub textures: Vec<Option<(vk::ImageView, Option<vk::Sampler>, ImageDim)>>,
    pub storage: Vec<Option<(vk::ImageView, ImageDim)>>,
    /// Sorted, deduplicated indices of populated `Some` slots in `textures`.
    pub(crate) tex_slots: Vec<u16>,
    /// Sorted, deduplicated indices of populated `Some` slots in `storage`.
    pub(crate) stor_slots: Vec<u16>,
    /// The looked-up table the shaders use ([`crate::texture::LookupRef`]).
    pub lookup: Option<crate::texture::LookupRef>,
}

impl ImageBindings {
    /// Room for that many texture and storage slots at once: filled slot by
    /// slot, the lists were reallocated some five times at each draw.
    pub fn reserve(&mut self, textures: usize, storage: usize) {
        self.textures
            .reserve_exact(textures.saturating_sub(self.textures.len()));
        self.storage
            .reserve_exact(storage.saturating_sub(self.storage.len()));
    }

    /// A 2D texture at `slot`.
    pub fn set_texture(&mut self, slot: u32, view: vk::ImageView, sampler: Option<vk::Sampler>) {
        self.set_texture_dim(slot, view, sampler, ImageDim::D2);
    }

    /// A texture of class `dim` at `slot`.
    pub fn set_texture_dim(
        &mut self,
        slot: u32,
        view: vk::ImageView,
        sampler: Option<vk::Sampler>,
        dim: ImageDim,
    ) {
        let i = slot as usize;
        if self.textures.len() <= i {
            self.textures.resize(i + 1, None);
        }
        if self.textures[i].is_none()
            && let Ok(s) = u16::try_from(slot)
        {
            if self.tex_slots.last().is_none_or(|&last| last < s) {
                self.tex_slots.push(s);
            } else if let Err(pos) = self.tex_slots.binary_search(&s) {
                self.tex_slots.insert(pos, s);
            }
        }
        self.textures[i] = Some((view, sampler, dim));
    }

    /// A 2D storage image at `slot`.
    pub fn set_storage(&mut self, slot: u32, view: vk::ImageView) {
        self.set_storage_dim(slot, view, ImageDim::D2);
    }

    /// A storage image of class `dim` at `slot`.
    pub fn set_storage_dim(&mut self, slot: u32, view: vk::ImageView, dim: ImageDim) {
        let i = slot as usize;
        if self.storage.len() <= i {
            self.storage.resize(i + 1, None);
        }
        if self.storage[i].is_none()
            && let Ok(s) = u16::try_from(slot)
        {
            if self.stor_slots.last().is_none_or(|&last| last < s) {
                self.stor_slots.push(s);
            } else if let Err(pos) = self.stor_slots.binary_search(&s) {
                self.stor_slots.insert(pos, s);
            }
        }
        self.storage[i] = Some((view, dim.for_storage()));
    }
}

fn clamp_mode(c: Clamp, mirror_once: bool) -> vk::SamplerAddressMode {
    match c {
        Clamp::Wrap => vk::SamplerAddressMode::REPEAT,
        Clamp::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        Clamp::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        Clamp::MirrorOnceToEdge if mirror_once => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        Clamp::MirrorOnceToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        Clamp::ClampToBorder | Clamp::MirrorOnceToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

fn filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Point => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

fn sampler_filter_limits(
    s: &SamplerDescriptor,
    aniso_limit: f32,
    lod_bias_limit: f32,
    aniso_floor: Option<f32>,
    user_bias: Option<f32>,
) -> (f32, f32) {
    let mut aniso = f32::from(s.max_aniso).max(1.0);
    let mut bias = s.lod_bias;
    let material = s.compare.is_none() && s.mip.is_some() && s.max_lod > s.min_lod;
    if material {
        if matches!((s.mag, s.min), (Filter::Linear, Filter::Linear)) {
            aniso = aniso.max(aniso_floor.unwrap_or(1.0));
        }
        bias += user_bias.unwrap_or_default();
    }
    (
        aniso.min(aniso_limit),
        bias.clamp(-lod_bias_limit, lod_bias_limit),
    )
}

/// The aspect of a format's image (depth/stencil formats are not colour).
/// Depth & stencil UAV shadow-texture synchronization specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthStencilShadowSpec {
    pub depth_shadow: vk::Format,
    pub stencil_shadow: Option<vk::Format>,
    pub needs_compute_sync: bool,
}

/// Returns `true` only for pooled/sub-allocated textures; dedicated committed
/// allocations must never emit redundant first-upload aliasing barriers.
pub const fn should_emit_aliasing_barrier(is_pooled_allocation: bool) -> bool {
    is_pooled_allocation
}

/// Maps a depth/stencil Vulkan format to its shadow UAV image format(s).
pub fn shadow_spec_for_depth(fmt: vk::Format) -> Option<DepthStencilShadowSpec> {
    match fmt {
        vk::Format::D32_SFLOAT => Some(DepthStencilShadowSpec {
            depth_shadow: vk::Format::R32_SFLOAT,
            stencil_shadow: None,
            needs_compute_sync: false,
        }),
        vk::Format::D16_UNORM => Some(DepthStencilShadowSpec {
            depth_shadow: vk::Format::R16_UNORM,
            stencil_shadow: None,
            needs_compute_sync: false,
        }),
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT => {
            Some(DepthStencilShadowSpec {
                depth_shadow: vk::Format::R32_SFLOAT,
                stencil_shadow: Some(vk::Format::R8_UINT),
                needs_compute_sync: true,
            })
        }
        _ => None,
    }
}

/// Direction of bidirectional Depth/Stencil <-> Shadow UAV synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthShadowSyncDirection {
    /// Copy depth/stencil image into shadow `R32_SFLOAT`/`R16_UNORM` (+ `R8_UINT`) UAVs.
    DepthToShadow,
    /// Copy shadow UAVs back into depth/stencil (via copy or compute+`FragDepth` pass).
    ShadowToDepth,
}

/// Plans the Sync2 barrier + copy/compute sync step for a depth/stencil shadow UAV.
pub fn plan_depth_shadow_sync(
    fmt: vk::Format,
    dir: DepthShadowSyncDirection,
    is_pooled: bool,
) -> Option<(DepthStencilShadowSpec, bool, bool)> {
    let spec = shadow_spec_for_depth(fmt)?;
    let emit_aliasing = should_emit_aliasing_barrier(is_pooled);
    let use_frag_depth_pass =
        dir == DepthShadowSyncDirection::ShadowToDepth && spec.needs_compute_sync;
    Some((spec, emit_aliasing, use_frag_depth_pass))
}

/// Probes optimal-tiling attachment+sampling support for formats that vary by GPU
/// generation (`E5B9G9R9_UFLOAT_PACK32` on RDNA1, `D16_UNORM_S8_UINT` across
/// vendors).
pub fn format_optimal_attachment_capable(
    props: vk::FormatProperties,
    is_depth_stencil: bool,
) -> bool {
    let attachment = if is_depth_stencil {
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::FormatFeatureFlags::COLOR_ATTACHMENT
    };
    props
        .optimal_tiling_features
        .contains(attachment | vk::FormatFeatureFlags::SAMPLED_IMAGE)
}

pub fn aspect_of(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            vk::ImageAspectFlags::DEPTH
        }
        vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT
        | vk::Format::D16_UNORM_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// The aspect sampled / copied as texel data (depth for depth/stencil).
pub(crate) fn data_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    let a = aspect_of(format);
    if a.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        a
    }
}

pub(crate) fn packed_stencil_offset(format: vk::Format) -> Option<usize> {
    match format {
        vk::Format::D24_UNORM_S8_UINT => Some(3),
        vk::Format::D32_SFLOAT_S8_UINT => Some(4),
        _ => None,
    }
}

impl ComputeRunner {
    /// Whether an optimal-tiling image of `format` supports `features`.
    pub fn format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        // SAFETY: a property query.
        let props = unsafe {
            self.instance
                .get_physical_device_format_properties(self.pdev, format)
        };
        props.optimal_tiling_features.contains(features)
    }

    pub(crate) fn device_local_type(&self, bits: u32) -> Result<u32, GpuError> {
        self.tier_memory_type(crate::memory::MemoryTier::VramMirror, bits, "create_image")
    }

    /// Creates a `width`×`height` image of `format`, seen through `components`
    /// (ignored for storage images, whose views must be identity).
    pub fn create_image_2d(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        storage: bool,
        components: vk::ComponentMapping,
    ) -> Result<GpuImage, GpuError> {
        self.create_image(&ImageSpec {
            format,
            width,
            height,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage,
            components,
        })
    }

    /// Creates an image of any [`ImageShape`] with `spec.mips` levels, and
    /// the views every class it can be bound as needs.
    pub fn create_image(&self, spec: &ImageSpec) -> Result<GpuImage, GpuError> {
        let _gpu_label = crate::gpu_times::label_named("create_image");
        if spec.width > 0 && spec.height > 0 && !self.is_device_lost() {
            let key = ImageSpareKey::from_spec(spec);
            let (reused, expired) = self
                .image_spares
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(&key, std::time::Instant::now());
            for img in expired {
                self.destroy_image_raw(img);
            }
            if let Some(img) = reused {
                return Ok(img);
            }
        }
        let format = spec.format;
        let aspect = aspect_of(format);
        let is_depth = aspect.contains(vk::ImageAspectFlags::DEPTH)
            || aspect.contains(vk::ImageAspectFlags::STENCIL);
        if is_depth && spec.storage {
            return Err(GpuError::Unsupported(
                "depth/stencil requires a separate storage image",
            ));
        }
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        if spec.storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        if is_depth {
            if self.format_supports(format, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            }
        } else if self.format_supports(format, vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT; // render targets are textures too
        }
        let (image_type, flags) = match spec.shape {
            ImageShape::D3 { depth } if !is_depth && depth <= self.image_limits[3] => (
                vk::ImageType::TYPE_3D,
                vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
            ),
            ImageShape::D3 { .. } => (vk::ImageType::TYPE_3D, vk::ImageCreateFlags::empty()),
            ImageShape::Cube { .. } => (
                vk::ImageType::TYPE_2D,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            ImageShape::D2 { layers } if cube_viewable(spec.width, spec.height, layers) => (
                vk::ImageType::TYPE_2D,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            ImageShape::D2 { .. } => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::empty()),
        };
        let twin_format = if is_depth {
            None
        } else {
            alias_twin_format(format)
                .filter(|&t| self.format_supports(t, vk::FormatFeatureFlags::SAMPLED_IMAGE))
        };
        let flags = if twin_format.is_some() {
            flags | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
        } else {
            flags
        };
        // A block-compressed image stored to: written through views in the
        // uncompressed format of its blocks. Not for 3D images of 16-byte blocks.
        let block_format = block_storage_format(format).filter(|&b| {
            spec.storage
                && !matches!(spec.shape, ImageShape::D3 { .. } | ImageShape::Cube { .. })
                && self.format_supports(b, vk::FormatFeatureFlags::STORAGE_IMAGE)
        });
        let flags = if block_format.is_some() {
            flags
                | vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE
                | vk::ImageCreateFlags::MUTABLE_FORMAT
                | vk::ImageCreateFlags::EXTENDED_USAGE
        } else {
            flags
        };
        // Two 32-bit channels are also one 64-bit texel to an atomic.
        let atomic_format = (spec.storage
            && self.optional.image_int64_atomics
            && matches!(format, vk::Format::R32G32_SFLOAT | vk::Format::R32G32_UINT)
            && matches!(spec.shape, ImageShape::D2 { .. })
            && self.format_supports(
                vk::Format::R64_UINT,
                vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC,
            ))
        .then_some(vk::Format::R64_UINT);
        let flags = if atomic_format.is_some() {
            flags | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
        } else {
            flags
        };
        let max_mips = 32
            - spec
                .width
                .max(spec.height)
                .max(spec.shape.depth())
                .leading_zeros();
        let mips = spec.mips.clamp(1, max_mips.max(1));
        let layers = spec.shape.layers();
        let components = if spec.storage {
            vk::ComponentMapping::default()
        } else {
            spec.components
        };
        // SAFETY: plain object creation on our device.
        unsafe {
            let mut view_formats = vec![format];
            view_formats.extend(twin_format);
            view_formats.extend(block_format);
            view_formats.extend(atomic_format);
            let mut format_list =
                vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
            let ci = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(image_type)
                .format(format)
                .extent(vk::Extent3D {
                    width: spec.width,
                    height: spec.height,
                    depth: spec.shape.depth(),
                })
                .mip_levels(mips)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let ci = if twin_format.is_some() || block_format.is_some() {
                ci.push_next(&mut format_list)
            } else {
                ci
            };
            let image = self.device.create_image(&ci, None)?;
            let req = self.device.get_image_memory_requirements(image);
            let mem_type = match self.device_local_type(req.memory_type_bits) {
                Ok(t) => t,
                Err(e) => {
                    self.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            let memory = match self.bind_new_image(image, &req, mem_type) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            let view_aspect = data_aspect(format);
            let depth = spec.shape.depth();
            let mut created_views: Vec<vk::ImageView> = Vec::with_capacity(4);
            let mut make_aspect_view_opts = |ty: vk::ImageViewType,
                                             layer_count: u32,
                                             aspect: vk::ImageAspectFlags,
                                             levels: u32,
                                             sampled_only: bool|
             -> Result<vk::ImageView, vk::Result> {
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(levels)
                    .layer_count(layer_count);
                let slice_count = if ty == vk::ImageViewType::TYPE_3D {
                    depth
                } else {
                    0
                };
                let effective_layers = if matches!(spec.shape, ImageShape::D3 { .. })
                    && ty != vk::ImageViewType::TYPE_3D
                {
                    depth
                } else {
                    layers
                };
                validate_image_view_bounds(
                    mips,
                    effective_layers,
                    depth,
                    ty,
                    range,
                    0,
                    slice_count,
                )?;
                let mut view_usage = vk::ImageViewUsageCreateInfo::default()
                    .usage(usage & !vk::ImageUsageFlags::STORAGE);
                let mut ci = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(ty)
                    .format(format)
                    .components(components)
                    .subresource_range(range);
                // Compressed-format views of a block-storage image cannot
                // carry STORAGE (only its block views do).
                if sampled_only || block_format.is_some() {
                    ci = ci.push_next(&mut view_usage);
                }
                let view = self.device.create_image_view(&ci, None)?;
                created_views.push(view);
                Ok(view)
            };
            let views_res: Result<
                (
                    vk::ImageView,
                    [Option<vk::ImageView>; 2],
                    Option<vk::ImageView>,
                ),
                vk::Result,
            > = (|| {
                let (view, alt_views) = match spec.shape {
                    ImageShape::D3 { depth } => {
                        let main = make_aspect_view_opts(
                            vk::ImageViewType::TYPE_3D,
                            1,
                            view_aspect,
                            mips,
                            false,
                        )?;
                        let alts = if !is_depth && depth <= self.image_limits[3] {
                            [
                                Some(make_aspect_view_opts(
                                    vk::ImageViewType::TYPE_2D,
                                    1,
                                    view_aspect,
                                    1,
                                    false,
                                )?),
                                Some(make_aspect_view_opts(
                                    vk::ImageViewType::TYPE_2D_ARRAY,
                                    depth,
                                    view_aspect,
                                    1,
                                    false,
                                )?),
                            ]
                        } else {
                            [None, None]
                        };
                        (main, alts)
                    }
                    ImageShape::Cube { .. } => {
                        // A cube view cannot carry STORAGE usage: strip STORAGE
                        // via ImageViewUsageCreateInfo while alt_views[1] keeps
                        // the storage-compatible 2D array view.
                        let main = make_aspect_view_opts(
                            CUBE_VIEW,
                            layers,
                            view_aspect,
                            mips,
                            spec.storage,
                        )?;
                        (
                            main,
                            [
                                Some(make_aspect_view_opts(
                                    vk::ImageViewType::TYPE_2D,
                                    1,
                                    view_aspect,
                                    mips,
                                    false,
                                )?),
                                Some(make_aspect_view_opts(
                                    vk::ImageViewType::TYPE_2D_ARRAY,
                                    layers,
                                    view_aspect,
                                    mips,
                                    false,
                                )?),
                            ],
                        )
                    }
                    ImageShape::D2 { layers } if layers > 1 => (
                        make_aspect_view_opts(
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            layers,
                            view_aspect,
                            mips,
                            false,
                        )?,
                        [
                            Some(make_aspect_view_opts(
                                vk::ImageViewType::TYPE_2D,
                                1,
                                view_aspect,
                                mips,
                                false,
                            )?),
                            if cube_viewable(spec.width, spec.height, layers) {
                                Some(make_aspect_view_opts(
                                    CUBE_VIEW,
                                    layers,
                                    view_aspect,
                                    mips,
                                    spec.storage,
                                )?)
                            } else {
                                None
                            },
                        ],
                    ),
                    ImageShape::D2 { .. } => (
                        make_aspect_view_opts(
                            vk::ImageViewType::TYPE_2D,
                            1,
                            view_aspect,
                            mips,
                            false,
                        )?,
                        [
                            None,
                            Some(make_aspect_view_opts(
                                vk::ImageViewType::TYPE_2D_ARRAY,
                                1,
                                view_aspect,
                                mips,
                                false,
                            )?),
                        ],
                    ),
                };
                let depth_stencil_attachment_view = if packed_stencil_offset(format).is_some()
                    && usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    && !matches!(spec.shape, ImageShape::D3 { .. })
                {
                    let ty = if layers > 1 {
                        vk::ImageViewType::TYPE_2D_ARRAY
                    } else {
                        vk::ImageViewType::TYPE_2D
                    };
                    Some(make_aspect_view_opts(ty, layers, aspect, 1, false)?)
                } else {
                    None
                };
                Ok((view, alt_views, depth_stencil_attachment_view))
            })();
            let (view, alt_views, depth_stencil_attachment_view) = match views_res {
                Ok(v) => v,
                Err(error) => {
                    for v in created_views {
                        self.device.destroy_image_view(v, None);
                    }
                    self.device.destroy_image(image, None);
                    self.free_image_memory(memory.own, memory.slot);
                    return Err(error.into());
                }
            };
            // Level 0 in the block format, storage-only (an uncompressed
            // view of a block-texel-compatible image holds one level).
            let mut block_views = [None, None];
            let mut atomic_views = [None, None];
            for (views, vf) in [
                (&mut block_views, block_format),
                (&mut atomic_views, atomic_format),
            ] {
                let Some(vf) = vf else { continue };
                let mut storage_only =
                    vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
                for (slot, (ty, count)) in [
                    (vk::ImageViewType::TYPE_2D, 1),
                    (vk::ImageViewType::TYPE_2D_ARRAY, layers),
                ]
                .into_iter()
                .enumerate()
                {
                    let ci = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(ty)
                        .format(vf)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(count),
                        )
                        .push_next(&mut storage_only);
                    views[slot] = self.device.create_image_view(&ci, None).ok();
                }
            }
            Ok(GpuImage {
                image,
                memory: memory.own,
                view,
                depth_stencil_attachment_view,
                alt_views,
                format,
                width: spec.width,
                height: spec.height,
                shape: spec.shape,
                mips,
                storage: spec.storage,
                pooled_slot: memory.slot,
                components,
                twin_format,
                twin: None,
                swizzled: None,
                block_views,
                atomic_views,
            })
        }
    }

    /// Sampled views of `img` in its [`GpuImage::twin_format`]: the same
    /// texels read in the other encoding (sRGB / UNORM), with no copy.
    pub fn make_twin(&self, img: &GpuImage) -> Result<GpuImage, GpuError> {
        let format = img
            .twin_format
            .ok_or(GpuError::Unsupported("image has no other encoding"))?;
        self.make_view_twin(img, format, img.components, false)
    }

    /// Sampled views of `img` in `format` (its own or its
    /// [`GpuImage::twin_format`]) with `components`: the swizzle of a T#
    /// that reads a written image ([`GpuImage::swizzled`]). Sampled only:
    /// storage views must keep the identity mapping.
    pub fn make_swizzled(
        &self,
        img: &GpuImage,
        format: vk::Format,
        components: vk::ComponentMapping,
    ) -> Result<GpuImage, GpuError> {
        if format != img.format && Some(format) != img.twin_format {
            return Err(GpuError::Unsupported("swizzled view in a foreign format"));
        }
        self.make_view_twin(img, format, components, true)
    }

    fn make_view_twin(
        &self,
        img: &GpuImage,
        format: vk::Format,
        components: vk::ComponentMapping,
        sampled_only: bool,
    ) -> Result<GpuImage, GpuError> {
        let _gpu_label = crate::gpu_times::label_named("make_twin");
        let layers = img.shape.layers();
        let mut created: Vec<vk::ImageView> = Vec::new();
        let mut make_with_levels = |ty: vk::ImageViewType,
                                    layer_count: u32,
                                    level_count: u32|
         -> Result<vk::ImageView, vk::Result> {
            let is_srgb = matches!(
                format,
                vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
            );
            let view_usage = if !is_srgb && !sampled_only {
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE
            } else {
                vk::ImageUsageFlags::SAMPLED
            };
            let mut usage = vk::ImageViewUsageCreateInfo::default().usage(view_usage);
            let ci = vk::ImageViewCreateInfo::default()
                .image(img.image)
                .view_type(ty)
                .format(format)
                .components(components)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(level_count)
                        .layer_count(layer_count),
                )
                .push_next(&mut usage);
            // SAFETY: a view of a live image of ours, created MUTABLE_FORMAT
            // with `format` in its format list.
            let v = unsafe { self.device.create_image_view(&ci, None)? };
            created.push(v);
            Ok(v)
        };
        let built: Result<(vk::ImageView, [Option<vk::ImageView>; 2]), vk::Result> = (|| {
            Ok(match img.shape {
                ImageShape::D3 { depth } => {
                    let main = make_with_levels(vk::ImageViewType::TYPE_3D, 1, img.mips)?;
                    let alts = if depth <= self.image_limits[3] {
                        [
                            Some(make_with_levels(vk::ImageViewType::TYPE_2D, 1, 1)?),
                            Some(make_with_levels(
                                vk::ImageViewType::TYPE_2D_ARRAY,
                                depth,
                                1,
                            )?),
                        ]
                    } else {
                        [None, None]
                    };
                    (main, alts)
                }
                ImageShape::Cube { .. } => (
                    make_with_levels(CUBE_VIEW, layers, img.mips)?,
                    [
                        Some(make_with_levels(vk::ImageViewType::TYPE_2D, 1, img.mips)?),
                        Some(make_with_levels(
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            layers,
                            img.mips,
                        )?),
                    ],
                ),
                ImageShape::D2 { layers } if layers > 1 => (
                    make_with_levels(vk::ImageViewType::TYPE_2D_ARRAY, layers, img.mips)?,
                    [
                        Some(make_with_levels(vk::ImageViewType::TYPE_2D, 1, img.mips)?),
                        if cube_viewable(img.width, img.height, layers) {
                            Some(make_with_levels(CUBE_VIEW, layers, img.mips)?)
                        } else {
                            None
                        },
                    ],
                ),
                ImageShape::D2 { .. } => (
                    make_with_levels(vk::ImageViewType::TYPE_2D, 1, img.mips)?,
                    [
                        None,
                        Some(make_with_levels(
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            1,
                            img.mips,
                        )?),
                    ],
                ),
            })
        })();
        let (view, alt_views) = match built {
            Ok(v) => v,
            Err(e) => {
                for v in created {
                    // SAFETY: just created, never used.
                    unsafe { self.device.destroy_image_view(v, None) };
                }
                return Err(e.into());
            }
        };
        Ok(GpuImage {
            image: img.image,
            memory: vk::DeviceMemory::null(),
            view,
            depth_stencil_attachment_view: None,
            alt_views,
            format,
            width: img.width,
            height: img.height,
            shape: img.shape,
            mips: img.mips,
            storage: false,
            pooled_slot: None,
            components,
            twin_format: None,
            twin: None,
            swizzled: None,
            block_views: [None, None],
            atomic_views: [None, None],
        })
    }

    /// Replaces level 0 of a single-slice image with tightly packed rows
    /// and leaves it in `GENERAL` layout.
    pub fn upload_image(&self, img: &GpuImage, tight: &[u8]) -> Result<(), GpuError> {
        self.upload_image_levels(img, tight, 1)
    }

    /// Replaces parts of a colour image of one layer.
    pub(crate) fn upload_image_parts(
        &self,
        img: &GpuImage,
        bytes: &[u8],
        parts: &[crate::texture_parts::Part],
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("upload_image_parts");
        let regions: Vec<vk::BufferImageCopy> = parts
            .iter()
            .map(|p| {
                vk::BufferImageCopy::default()
                    .buffer_offset(p.offset as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(data_aspect(img.format))
                            .mip_level(p.level)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: p.at[0] as i32,
                        y: p.at[1] as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: p.size[0],
                        height: p.size[1],
                        depth: 1,
                    })
            })
            .collect();
        let staging = self.image_staging(bytes)?;
        let regions = staging.place(&regions);
        // The rest of the image stays: not from UNDEFINED, which may lose it.
        let keep = vk::ImageLayout::GENERAL;
        let result = self.one_shot(|dev, cmd| {
            record_image_upload_from(dev, cmd, img, staging.buffer(), &regions, keep);
        });
        self.retire_staging(staging);
        result
    }

    /// Copies multiple rectangles from `src` into `img` under a single
    /// pipeline barrier and layout transition pair.
    pub(crate) fn copy_buffer_to_parts(
        &self,
        img: &GpuImage,
        src: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) -> Result<(), GpuError> {
        if regions.is_empty() {
            return Ok(());
        }
        let _gpu_label = crate::gpu_times::label_named("title copies, into images");
        self.one_shot(|dev, cmd| {
            let written = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER
                        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(
                    vk::AccessFlags2::SHADER_WRITE
                        | vk::AccessFlags2::TRANSFER_WRITE
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            // SAFETY: recording into the batch's command buffer.
            unsafe {
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&written),
                );
            }
            record_image_upload_from(dev, cmd, img, src, regions, vk::ImageLayout::GENERAL);
        })
    }

    /// Replaces a part of a colour image of one layer with what `src` holds
    /// when the commands before this one are done, in rows of `row_texels`.
    pub(crate) fn copy_buffer_to_part(
        &self,
        img: &GpuImage,
        src: vk::Buffer,
        part: &crate::texture_parts::Part,
        offset: u64,
        row_texels: u32,
    ) -> Result<(), GpuError> {
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .buffer_row_length(row_texels)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(data_aspect(img.format))
                    .mip_level(part.level)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: part.at[0] as i32,
                y: part.at[1] as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: part.size[0],
                height: part.size[1],
                depth: 1,
            })];
        self.copy_buffer_to_parts(img, src, &region)
    }

    /// Replaces the image's contents with `tight`: for each level from 0,
    /// each slice (layer or 3D slice) of tightly packed rows (or BCn block
    /// rows). Only the levels `tight` covers are written.
    pub fn upload_image_levels(
        &self,
        img: &GpuImage,
        tight: &[u8],
        block: u32,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("upload_image_levels");
        if let Some(stencil_offset) = packed_stencil_offset(img.format) {
            let layout = PackedDepthStencil::new(img, tight.len(), stencil_offset);
            let mut planes = vec![0; layout.plane_bytes];
            layout.unpack(tight, &mut planes);
            let staging = self.image_staging(&planes)?;
            let copies = staging.place(&layout.copies);
            let result = self.one_shot(|dev, cmd| {
                record_image_upload(dev, cmd, img, staging.buffer(), &copies);
            });
            self.retire_staging(staging);
            return result;
        }
        let regions = copy_regions(img, tight.len(), block);
        let staging = self.image_staging(tight)?;
        let regions = staging.place(&regions);
        let result = self.one_shot(|dev, cmd| {
            record_image_upload(dev, cmd, img, staging.buffer(), &regions);
        });
        self.retire_staging(staging);
        result
    }

    /// [`Self::upload_image_levels`] for a packed depth/stencil image that
    /// writes the depth aspect only: the stencil the GPU holds survives a
    /// re-upload from title memory. Other formats upload as usual.
    pub fn upload_depth_keep_stencil(
        &self,
        img: &GpuImage,
        tight: &[u8],
        block: u32,
    ) -> Result<(), GpuError> {
        let Some(stencil_offset) = packed_stencil_offset(img.format) else {
            return self.upload_image_levels(img, tight, block);
        };
        let _gpu_label = crate::gpu_times::label_named("upload_depth_keep_stencil");
        let layout = PackedDepthStencil::new(img, tight.len(), stencil_offset);
        let mut planes = vec![0; layout.plane_bytes];
        layout.unpack(tight, &mut planes);
        let depth_only: Vec<vk::BufferImageCopy> = layout
            .copies
            .iter()
            .filter(|c| c.image_subresource.aspect_mask == vk::ImageAspectFlags::DEPTH)
            .copied()
            .collect();
        let staging = self.image_staging(&planes)?;
        let depth_only = staging.place(&depth_only);
        let result = self.one_shot(|dev, cmd| {
            record_image_upload_from(
                dev,
                cmd,
                img,
                staging.buffer(),
                &depth_only,
                vk::ImageLayout::GENERAL,
            );
        });
        self.retire_staging(staging);
        result
    }

    /// Replaces level 0 of a single-slice linear image from `src` with an
    /// explicit `row_pitch_texels` (`0` = tightly packed), avoiding `detile.slang`
    /// and VRAM detile buffer allocations for 256-byte-pitched linear textures
    /// (such as Bink 3840x2160 / 1920x1080 R8_UNORM video planes).
    pub fn upload_image_linear_pitched(
        &self,
        img: &GpuImage,
        src: &[u8],
        row_pitch_texels: u32,
        block: u32,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("upload_image_linear_pitched");
        if packed_stencil_offset(img.format).is_some()
            || matches!(
                img.format,
                vk::Format::D16_UNORM
                    | vk::Format::D32_SFLOAT
                    | vk::Format::D24_UNORM_S8_UINT
                    | vk::Format::D32_SFLOAT_S8_UINT
            )
        {
            return self.upload_image_levels(img, src, block);
        }
        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(row_pitch_texels)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            });
        let staging = self.image_staging(src)?;
        let regions = staging.place(&[region]);
        let result = self.one_shot(|dev, cmd| {
            record_image_upload(dev, cmd, img, staging.buffer(), &regions);
        });
        self.retire_staging(staging);
        result
    }

    /// Acquires a host-visible staging `BdaBuffer` of at least `min_size` bytes
    /// from the runner's pool, or allocates a new power-of-two buffer.
    pub(crate) fn acquire_staging_buffer(
        &self,
        min_size: u64,
    ) -> Result<crate::runner::BdaBuffer, GpuError> {
        let want = min_size.max(4096);
        let max_acceptable = want.max(64 * 1024).saturating_mul(4);
        {
            let mut pool = self.staging_pool.lock().unwrap_or_else(|e| e.into_inner());
            // The newest of just the size, which leaves the oldest to go;
            // else the smallest that will do.
            let just = want.next_power_of_two();
            let best = pool
                .iter()
                .rposition(|(b, _)| b.0.size == just)
                .or_else(|| {
                    pool.iter()
                        .enumerate()
                        .filter(|(_, (b, _))| b.0.size >= want && b.0.size <= max_acceptable)
                        .min_by_key(|(_, (b, _))| b.0.size)
                        .map(|(i, _)| i)
                });
            if let Some(idx) = best {
                return Ok(pool.remove(idx).0.0);
            }
        }
        self.alloc_bda_buffer(want.next_power_of_two())
    }

    /// Returns a host-visible staging `BdaBuffer` to the batch's pending list
    /// (if a batch is open) or directly to `staging_pool`, avoiding per-upload `vkAllocateMemory`/`vkFreeMemory` stalls.
    pub(crate) fn recycle_staging_buffer(&self, buf: crate::runner::BdaBuffer) {
        self.free_bda_buffer(buf);
    }

    /// `tight` in upload memory: a piece of an arena, or a pooled buffer.
    fn image_staging(&self, tight: &[u8]) -> Result<Staging, GpuError> {
        if let Some(piece) = self.arena_staging(tight) {
            return Ok(piece);
        }
        let mut staging = self.acquire_staging_buffer(tight.len().max(4) as u64)?;
        unsafe { staging.as_mut_slice::<u8>(tight.len()) }.copy_from_slice(tight);
        Ok(Staging::Buffer(staging))
    }

    /// [`Self::image_staging`] for a detile's source, read by address.
    fn detile_staging(&self, src: &[u8]) -> Result<Staging, GpuError> {
        if let Some(piece) = self.arena_staging(src) {
            return Ok(piece);
        }
        let mut staging = self.alloc_bda_buffer(src.len().max(16) as u64)?;
        // SAFETY: the staging buffer holds `src.len()` bytes.
        unsafe { staging.as_mut_slice::<u8>(src.len()).copy_from_slice(src) };
        Ok(Staging::Buffer(staging))
    }

    /// Upload independent, tightly packed single-slice RGBA/BGRA images.
    /// Each worker records from its own command pool. Submission and resource
    /// reclamation happen on the calling thread after every worker joins.
    pub(crate) fn upload_replay_planes(
        &self,
        images: &[GpuImage],
        planes: &[crate::replay::SurfaceSnapshot],
    ) -> Result<(), GpuError> {
        if let ([image], [plane]) = (images, planes) {
            return self.upload_image(image, &plane.pixels);
        }
        let mut staging = Vec::with_capacity(planes.len());
        let result = (|| {
            if images.is_empty() || images.len() != planes.len() {
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED.into());
            }
            for plane in planes {
                staging.push(self.image_staging(&plane.pixels)?);
            }
            let jobs: Vec<_> = images
                .iter()
                .zip(&staging)
                .zip(planes)
                .map(|((image, buffer), plane)| {
                    (
                        image,
                        buffer.buffer(),
                        buffer.place(&copy_regions(image, plane.pixels.len(), 1)),
                    )
                })
                .collect();
            self.record_and_submit_independent(&jobs, |dev, cmd, (image, buffer, regions)| {
                record_image_upload(dev, cmd, image, *buffer, regions);
            })
            .map_err(GpuError::from)
        })();
        for buffer in staging {
            self.retire_staging(buffer);
        }
        result
    }

    /// Detiles `src` (title-memory bytes of every level and slice) on the GPU
    /// with `detile.slang` and copies the tightly packed result into `img`,
    /// in one submission: no CPU detiling, no tight copy through the CPU.
    /// `jobs` place each slice; `tight_len` is the packed size
    /// ([`Self::upload_image_levels`]'s layout).
    pub fn upload_image_detiled_gpu(
        &self,
        img: &GpuImage,
        src: &[u8],
        jobs: &[GpuDetileJob],
        tight_len: usize,
        block: u32,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("upload_image_detiled_gpu");
        validate_detile_jobs(jobs, src.len(), tight_len)?;
        validate_detile_dispatch_limits(jobs, self.max_workgroup_count)?;
        let (hash, words) = detile_spv();
        let pipeline = self.pipeline_for_now_hashed(hash, words)?;
        let regions = copy_regions(img, tight_len, block);
        // The kept pair when not deferred and no other upload holds it: grown to fit, reused.
        if !crate::batch::in_title_work()
            && let Ok(mut kept) = self.detile_scratch.try_lock()
        {
            let (want_src, want_tight) = (src.len().max(16) as u64, tight_len.max(16) as u64);
            if kept[0].as_ref().is_none_or(|k| k.0.size < want_src) {
                if let Some(old) = kept[0].take() {
                    self.free_bda_buffer(old.0);
                }
                // Room to grow into: the next plane is often a little larger.
                kept[0] = Some(crate::runner::KeptBuffer(
                    self.alloc_bda_buffer(want_src.next_power_of_two())?,
                ));
            }
            if kept[1].as_ref().is_none_or(|k| k.0.size < want_tight) {
                if let Some(old) = kept[1].take() {
                    self.free_bda_buffer(old.0);
                }
                kept[1] = Some(crate::runner::KeptBuffer(
                    self.alloc_vram_bda_buffer(want_tight.next_power_of_two(), &[])?,
                ));
            }
            let [Some(staging), Some(tight)] = &mut *kept else {
                unreachable!()
            };
            // SAFETY: the staging buffer holds at least `src.len()` bytes.
            unsafe { staging.0.as_mut_slice::<u8>(src.len()).copy_from_slice(src) };
            let layout = self.pipe_layout;
            let (src_bda, tight_bda, tight_buf) = (staging.0.bda, tight.0.bda, tight.0.buffer);
            // `one_shot` waits for the work: the pair is free again after it.
            return self.one_shot(|dev, cmd| unsafe {
                record_detile_upload(
                    dev, cmd, layout, pipeline, img, src_bda, tight_bda, tight_buf, jobs, &regions,
                );
            });
        }
        let staging = self.detile_staging(src)?;
        let tight = match self.alloc_vram_bda_buffer(tight_len.max(16) as u64, &[]) {
            Ok(b) => b,
            Err(e) => {
                self.retire_staging(staging);
                return Err(e);
            }
        };
        let layout = self.pipe_layout;
        let (src_bda, tight_bda, tight_buf) = (staging.bda(), tight.bda, tight.buffer);
        let result = self.one_shot(|dev, cmd| unsafe {
            record_detile_upload(
                dev, cmd, layout, pipeline, img, src_bda, tight_bda, tight_buf, jobs, &regions,
            );
        });
        self.retire_staging(staging);
        self.free_bda_buffer(tight);
        result
    }

    /// GPU compute detile path wired through [`crate::gpu_decode::GpuDetileRing`]
    /// (`STRATA_GPU_DETILE`) for burst-to-steady staging budget accounting.
    pub fn upload_image_detiled_with_ring(
        &self,
        ring: &mut crate::gpu_decode::GpuDetileRing,
        img: &GpuImage,
        src: &[u8],
        jobs: &[GpuDetileJob],
        tight_len: usize,
        block: u32,
    ) -> Result<(), GpuError> {
        if !ring.enabled {
            return Err(GpuError::Unsupported("STRATA_GPU_DETILE is disabled"));
        }
        // Over-budget staging is refused so the caller takes the CPU path
        // instead of exceeding the configured burst ceiling.
        if ring.alloc(src.len() as u64).is_none() {
            return Err(GpuError::Unsupported("GPU detile staging budget exhausted"));
        }
        let result = self.upload_image_detiled_gpu(img, src, jobs, tight_len, block);
        if result.is_ok() {
            ring.jobs_dispatched += 1;
        }
        result
    }

    /// 3-stage GPU compute BCPack decoder wired through
    /// [`crate::gpu_decode::GpuBcpackDecoder`] (`STRATA_GPU_BCPACK`).
    pub fn dispatch_gpu_bcpack(
        &self,
        decoder: &crate::gpu_decode::GpuBcpackDecoder,
        src_bda: u64,
        scratch_symbols_bda: u64,
        scratch_lz_bda: u64,
        dst_bda: u64,
        block_count: u32,
        bc_format: u16,
    ) -> Result<[(crate::gpu_decode::BcpackStagePushConstants, [u32; 3]); 3], GpuError> {
        let plan = crate::gpu_decode::BcpackGpuDispatchPlan::plan(block_count, bc_format);
        Ok(decoder.build_stage_dispatches(
            plan,
            src_bda,
            scratch_symbols_bda,
            scratch_lz_bda,
            dst_bda,
        ))
    }

    /// Patches a device-local raw-texture mirror with dirty `(dword, value)`
    /// writes (`scatter_upload.slang`), then detiles the mirror into `img`
    /// (`detile.slang`), all in one submission: only the changed dwords cross
    /// the bus. `mirror` holds the title-memory layout `jobs` read.
    pub fn patch_mirror_and_detile(
        &self,
        img: &GpuImage,
        mirror: &crate::runner::BdaBuffer,
        entries: &[(u32, u32)],
        jobs: &[GpuDetileJob],
        tight_len: usize,
        block: u32,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("patch_mirror_and_detile");
        validate_mirror_patch(jobs, mirror.size, tight_len, entries)?;
        validate_detile_dispatch_limits(jobs, self.max_workgroup_count)?;
        if (entries.len() as u64).div_ceil(64) > u64::from(self.max_workgroup_count[0]) {
            return Err(GpuError::Unsupported(
                "GPU mirror patch exceeds dispatch limits",
            ));
        }
        let mirror_bda = mirror.bda;
        let (dhash, dwords) = detile_spv();
        let detile = self.pipeline_for_now_hashed(dhash, dwords)?;
        let scatter = if entries.is_empty() {
            None
        } else {
            let (shash, swords) = scatter_upload_spv();
            Some(self.pipeline_for_now_hashed(shash, swords)?)
        };
        let regions = copy_regions(img, tight_len, block);
        let mut ent = self.alloc_bda_buffer((entries.len() * 8).max(16) as u64)?;
        // SAFETY: the buffer holds `entries.len() * 8` bytes.
        let dst = unsafe { ent.as_mut_slice::<u32>(entries.len() * 2) };
        for (pair, &(off, val)) in dst.chunks_exact_mut(2).zip(entries) {
            pair[0] = off;
            pair[1] = val;
        }
        let tight = match self.alloc_vram_bda_buffer(tight_len.max(16) as u64, &[]) {
            Ok(b) => b,
            Err(e) => {
                self.free_bda_buffer(ent);
                return Err(e);
            }
        };
        let layout = self.pipe_layout;
        let (ent_bda, tight_bda, tight_buf) = (ent.bda, tight.bda, tight.buffer);
        let count = entries.len() as u32;
        let result = self.one_shot(|dev, cmd| unsafe {
            if let Some(scatter) = scatter {
                let host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::HOST)
                    .src_access_mask(vk::AccessFlags2::HOST_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ,
                    )];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&host),
                );
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, scatter);
                let pc = crate::passes::scatter_upload_push(mirror_bda, ent_bda, count, 0, 0);
                dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
                dev.cmd_dispatch(cmd, count.div_ceil(64), 1, 1);
            }
            record_detile_upload(
                dev, cmd, layout, detile, img, mirror_bda, tight_bda, tight_buf, jobs, &regions,
            );
        });
        self.free_bda_buffer(ent);
        self.free_bda_buffer(tight);
        result
    }

    /// Lands an owed image in title memory and refreshes a cached texture
    /// over that memory from it, all on the GPU in the open batch (no CPU
    /// wait): `owed` is copied to a VRAM buffer and retiled into title
    /// memory at `owed_bda` (`detile.slang` in retile mode), then the
    /// container's tiled bytes at `cont_bda` are detiled into `cont`.
    /// Paying the owed image with a GPU read-back, a CPU retile and a full
    /// CPU re-read of the container instead was ~40% of the replay thread
    /// (run G90: small GPU-written images inside a 7.6 MB BC7 array).
    pub fn land_alias_gpu(
        &self,
        owed: &[AliasLanding<'_>],
        cont: Option<AliasLanding<'_>>,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("land_alias_gpu");
        let check = |l: &AliasLanding<'_>| -> Result<Vec<vk::BufferImageCopy>, GpuError> {
            match l.xfer {
                TileXfer::Jobs(jobs) => {
                    validate_detile_jobs(jobs, l.foot, l.tight)?;
                    validate_detile_dispatch_limits(jobs, self.max_workgroup_count)?;
                }
                TileXfer::Table { count, dwords, .. } => {
                    let words = u64::from(count) * u64::from(dwords);
                    if !matches!(dwords, 1 | 2 | 4)
                        || words * 4 != l.tight as u64
                        || words.div_ceil(64) > u64::from(self.max_workgroup_count[0])
                    {
                        return Err(GpuError::Unsupported("land_alias_gpu: bad offset table"));
                    }
                }
            }
            let r = copy_regions_for_data(l.image, l.tight, l.block);
            if r.len() as u32 != l.image.mips {
                return Err(GpuError::Unsupported("land_alias_gpu: levels not covered"));
            }
            Ok(r)
        };
        let cont_regions = match &cont {
            Some(c) => check(c)?,
            None => Vec::new(),
        };
        let mut owed_regions = Vec::with_capacity(owed.len());
        for o in owed {
            owed_regions.push(check(o)?);
        }
        let (dhash, dwords) = detile_spv();
        let detile = self.pipeline_for_now_hashed(dhash, dwords)?;
        let (thash, twords) = table_retile_spv();
        let table = self.pipeline_for_now_hashed(thash, twords)?;
        let mut bufs = Vec::with_capacity(owed.len() + 1);
        for o in owed.iter().chain(cont.as_ref()) {
            match self.alloc_vram_bda_buffer(o.tight.max(16) as u64, &[]) {
                Ok(b) => bufs.push(b),
                Err(e) => {
                    for b in bufs {
                        self.free_bda_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        let layout = self.pipe_layout;
        let tmp: Vec<(u64, vk::Buffer)> = bufs.iter().map(|x| (x.bda, x.buffer)).collect();
        let push = |dev: &ash::Device, cmd: vk::CommandBuffer, pc: &[u8; 32]| unsafe {
            dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, pc);
        };
        let table_pc = |tight: u64, title: u64, tbl: u64, count: u32, dwords: u32, retile: bool| {
            let mut pc = [0u8; 32];
            pc[0..8].copy_from_slice(&tight.to_le_bytes());
            pc[8..16].copy_from_slice(&title.to_le_bytes());
            pc[16..24].copy_from_slice(&tbl.to_le_bytes());
            pc[24..28].copy_from_slice(&count.to_le_bytes());
            let flags = dwords | if retile { 0x100 } else { 0 };
            pc[28..32].copy_from_slice(&flags.to_le_bytes());
            pc
        };
        let result = self.one_shot(|dev, cmd| unsafe {
            for (o, (&(_, a_buf), regions)) in owed.iter().zip(tmp.iter().zip(&owed_regions)) {
                // Prior writes to the owed image (it was drawn or stored to).
                barrier_image(
                    dev,
                    cmd,
                    o.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    o.image.image,
                    vk::ImageLayout::GENERAL,
                    a_buf,
                    regions,
                );
            }
            let to_compute = [vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_WRITE,
                )];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_compute),
            );
            for (o, &(a_bda, _)) in owed.iter().zip(&tmp) {
                match o.xfer {
                    TileXfer::Jobs(jobs) => {
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, detile);
                        for j in jobs {
                            let mut pc = [0u8; 32];
                            pc[0..8].copy_from_slice(&(a_bda + j.dst_offset).to_le_bytes());
                            pc[8..16].copy_from_slice(&(o.bda + j.src_offset).to_le_bytes());
                            pc[16..20].copy_from_slice(&j.width.to_le_bytes());
                            pc[20..24].copy_from_slice(&j.height.to_le_bytes());
                            pc[24..28].copy_from_slice(&j.bpp.to_le_bytes());
                            let mode = j.mode | crate::gpu_decode::SHADER_MODE_RETILE;
                            pc[28..32].copy_from_slice(&mode.to_le_bytes());
                            push(dev, cmd, &pc);
                            dev.cmd_dispatch(cmd, j.width.div_ceil(8), j.height.div_ceil(8), 1);
                        }
                    }
                    TileXfer::Table {
                        bda: tbl,
                        count,
                        dwords,
                    } => {
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, table);
                        push(dev, cmd, &table_pc(a_bda, o.bda, tbl, count, dwords, true));
                        dev.cmd_dispatch(cmd, (count * dwords).div_ceil(64), 1, 1);
                    }
                }
            }
            if let (Some(c), Some(&(b_bda, b_buf))) = (&cont, tmp.last()) {
                // The retiled title bytes are read below (the barriers
                // order these compute writes before the compute reads).
                match c.xfer {
                    TileXfer::Jobs(jobs) => record_detile_upload(
                        dev,
                        cmd,
                        layout,
                        detile,
                        c.image,
                        c.bda,
                        b_bda,
                        b_buf,
                        jobs,
                        &cont_regions,
                    ),
                    TileXfer::Table {
                        bda: tbl,
                        count,
                        dwords,
                    } => {
                        let before = [vk::MemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::HOST
                                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                            )
                            .src_access_mask(
                                vk::AccessFlags2::HOST_WRITE | vk::AccessFlags2::SHADER_WRITE,
                            )
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(
                                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ,
                            )];
                        dev.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&before),
                        );
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, table);
                        push(dev, cmd, &table_pc(b_bda, c.bda, tbl, count, dwords, false));
                        dev.cmd_dispatch(cmd, (count * dwords).div_ceil(64), 1, 1);
                        let to_copy = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                        dev.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&to_copy),
                        );
                        barrier_image(
                            dev,
                            cmd,
                            c.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        );
                        dev.cmd_copy_buffer_to_image(
                            cmd,
                            b_buf,
                            c.image.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &cont_regions,
                        );
                        barrier_image(
                            dev,
                            cmd,
                            c.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                        );
                    }
                }
            }
            // Later title commands read the landed title memory (and the
            // refreshed container) on the GPU.
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
        });
        for x in bufs {
            self.free_bda_buffer(x);
        }
        result
    }

    /// Copies the 8-bit `STENCIL` aspect of `src` (`D32_SFLOAT_S8_UINT` or
    /// `D24_UNORM_S8_UINT`) into `dst` (`R32_SFLOAT`, widened to 32-bit raw
    /// unsigned integer bits matching `Repack::Widen { bytes: 1 }`) entirely
    /// on the GPU, ordered inside the open command batch when deferred.
    pub fn copy_stencil_to_r32(&self, src: &GpuImage, dst: &GpuImage) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("copy_stencil_to_r32");
        if !matches!(
            src.format,
            vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
        ) || dst.format != vk::Format::R32_SFLOAT
            || src.width != dst.width
            || src.height != dst.height
            || src.mips != 1
            || dst.mips != 1
            || src.shape.layers() != dst.shape.layers()
            || src.width == 0
            || src.height == 0
        {
            return Err(GpuError::Unsupported(
                "copy_stencil_to_r32: incompatible images",
            ));
        }
        self.widening_copy(
            (src, vk::ImageAspectFlags::STENCIL),
            (dst, vk::ImageAspectFlags::COLOR),
            4,
            stencil_widen_words(),
        )
    }

    /// Writes the 16-bit steps of `src` (R16_UNORM or R16_UINT) as the depth
    /// of `dst`, a plane the title holds in 16 bits and the host in 32-bit
    /// floats. The stencil of `dst` stays as it is.
    pub fn copy_unorm16_to_depth32(&self, src: &GpuImage, dst: &GpuImage) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("copy_unorm16_to_depth32");
        if !matches!(src.format, vk::Format::R16_UNORM | vk::Format::R16_UINT)
            || !matches!(
                dst.format,
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
            )
            || src.width != dst.width
            || src.height != dst.height
            || src.shape.layers() < dst.shape.layers()
            || src.width == 0
            || src.height == 0
        {
            return Err(GpuError::Unsupported(
                "copy_unorm16_to_depth32: incompatible images",
            ));
        }
        self.widening_copy(
            (src, vk::ImageAspectFlags::COLOR),
            (dst, vk::ImageAspectFlags::DEPTH),
            2,
            unorm16_depth_words(),
        )
    }

    /// The buffer on the card kept in `slot`, made larger if it is under
    /// `want` bytes. Work that writes it ends with [`scratch_barrier`] or
    /// one that covers as much: the next to use it starts at once.
    fn card_scratch<'a>(
        &self,
        slot: &'a mut Option<crate::runner::KeptBuffer>,
        want: u64,
    ) -> Result<&'a crate::runner::BdaBuffer, GpuError> {
        if slot.as_ref().is_none_or(|k| k.0.size < want) {
            if let Some(old) = slot.take() {
                self.free_bda_buffer(old.0);
            }
            let size = want.max(16).next_power_of_two();
            *slot = Some(crate::runner::KeptBuffer(
                self.alloc_vram_bda_buffer(size, &[])?,
            ));
        }
        match slot {
            Some(kept) => Ok(&kept.0),
            None => unreachable!("it was just made"),
        }
    }

    /// Copies an aspect of `src` into one of `dst` (level 0, every layer of
    /// `dst`) through `spv`, which widens the `per_word` texels packed in
    /// each 32-bit word to 32 bits each.
    fn widening_copy(
        &self,
        (src, src_aspect): (&GpuImage, vk::ImageAspectFlags),
        (dst, dst_aspect): (&GpuImage, vk::ImageAspectFlags),
        per_word: u64,
        spv: &[u32],
    ) -> Result<(), GpuError> {
        let layers = dst.shape.layers();
        let texels = (src.width as u64) * (src.height as u64) * u64::from(layers);
        let word_count = texels.div_ceil(per_word);
        if word_count == 0 || word_count > u64::from(u32::MAX) {
            return Err(GpuError::Unsupported("widening copy: image too large"));
        }
        let wg_x = word_count.div_ceil(64) as u32;
        if wg_x > self.max_workgroup_count[0] {
            return Err(GpuError::Unsupported(
                "widening copy: dispatch exceeds device limit",
            ));
        }
        let pipe = self.pipeline_for_now(spv, None)?;
        let src_bytes = (word_count * 4).max(16);
        let dst_bytes = (word_count * per_word * 4).max(16);
        // Kept between copies: made anew, two allocations on the card each
        // took 2% of the replay thread (run G293). The copy ends with a
        // barrier for all that follows it.
        let mut kept = self.widen_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let [src_slot, dst_slot] = &mut *kept;
        let src_buf = self.card_scratch(src_slot, src_bytes)?;
        let dst_buf = self.card_scratch(dst_slot, dst_bytes)?;
        let to_buf = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(src_aspect)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(layers),
            )
            .image_extent(vk::Extent3D {
                width: src.width,
                height: src.height,
                depth: 1,
            })];
        let to_img = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(dst_aspect)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(layers),
            )
            .image_extent(vk::Extent3D {
                width: dst.width,
                height: dst.height,
                depth: 1,
            })];
        let mut pc = [0u8; 20];
        pc[0..8].copy_from_slice(&src_buf.bda.to_le_bytes());
        pc[8..16].copy_from_slice(&dst_buf.bda.to_le_bytes());
        pc[16..20].copy_from_slice(&(word_count as u32).to_le_bytes());
        let layout = self.pipe_layout;
        let result = self.one_shot(|dev, cmd| unsafe {
            barrier_image(
                dev,
                cmd,
                src,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
            );
            dev.cmd_copy_image_to_buffer(
                cmd,
                src.image,
                vk::ImageLayout::GENERAL,
                src_buf.buffer,
                &to_buf,
            );
            let to_compute = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ)];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_compute),
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
            dev.cmd_dispatch(cmd, wg_x, 1, 1);
            let to_copy = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_copy),
            );
            barrier_image(
                dev,
                cmd,
                dst,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            dev.cmd_copy_buffer_to_image(
                cmd,
                dst_buf.buffer,
                dst.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &to_img,
            );
            barrier_image(
                dev,
                cmd,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
            );
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
        });
        result
    }

    /// Copies bytes `src_off..src_off + len` of `img`'s title-memory form (its
    /// levels retiled as `xfer` says, `foot` bytes that the retile covers whole)
    /// into `dst` at `dst_off`, all on the GPU in the open batch: a title copy
    /// out of memory an image the GPU drew owes, without waiting for it.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_owed_range(
        &self,
        img: &GpuImage,
        xfer: TileXfer<'_>,
        tight: usize,
        block: u32,
        foot: usize,
        src_off: u64,
        len: u64,
        dst: vk::Buffer,
        dst_off: u64,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("copy_owed_range");
        if len == 0 || src_off.saturating_add(len) > foot as u64 {
            return Err(GpuError::Unsupported("copy_owed_range: outside the image"));
        }
        match xfer {
            TileXfer::Jobs(jobs) => {
                validate_detile_jobs(jobs, foot, tight)?;
                validate_detile_dispatch_limits(jobs, self.max_workgroup_count)?;
            }
            TileXfer::Table { count, dwords, .. } => {
                let words = u64::from(count) * u64::from(dwords);
                if words * 4 != tight as u64
                    || words.div_ceil(64) > u64::from(self.max_workgroup_count[0])
                {
                    return Err(GpuError::Unsupported("copy_owed_range: bad offset table"));
                }
            }
        }
        let regions = copy_regions_for_data(img, tight, block);
        if regions.len() as u32 != img.mips {
            return Err(GpuError::Unsupported("copy_owed_range: levels not covered"));
        }
        let (dhash, dwords) = detile_spv();
        let detile = self.pipeline_for_now_hashed(dhash, dwords)?;
        let (thash, twords) = table_retile_spv();
        let table = self.pipeline_for_now_hashed(thash, twords)?;
        let a = self.alloc_vram_bda_buffer(tight.max(16) as u64, &[])?;
        let b = match self.alloc_vram_bda_buffer(foot.max(16) as u64, &[]) {
            Ok(b) => b,
            Err(e) => {
                self.free_bda_buffer(a);
                return Err(e);
            }
        };
        let layout = self.pipe_layout;
        let (a_bda, a_buf, b_bda, b_buf) = (a.bda, a.buffer, b.bda, b.buffer);
        let result = self.one_shot(|dev, cmd| unsafe {
            barrier_image(
                dev,
                cmd,
                img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
            );
            dev.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::GENERAL, a_buf, &regions);
            let to_compute = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::UNIFORM_READ
                        | vk::AccessFlags2::SHADER_WRITE,
                )];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_compute),
            );
            match xfer {
                TileXfer::Jobs(jobs) => {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, detile);
                    for j in jobs {
                        let mut pc = [0u8; 32];
                        pc[0..8].copy_from_slice(&(a_bda + j.dst_offset).to_le_bytes());
                        pc[8..16].copy_from_slice(&(b_bda + j.src_offset).to_le_bytes());
                        pc[16..20].copy_from_slice(&j.width.to_le_bytes());
                        pc[20..24].copy_from_slice(&j.height.to_le_bytes());
                        pc[24..28].copy_from_slice(&j.bpp.to_le_bytes());
                        let mode = j.mode | crate::gpu_decode::SHADER_MODE_RETILE;
                        pc[28..32].copy_from_slice(&mode.to_le_bytes());
                        dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
                        dev.cmd_dispatch(cmd, j.width.div_ceil(8), j.height.div_ceil(8), 1);
                    }
                }
                TileXfer::Table {
                    bda: tbl,
                    count,
                    dwords,
                } => {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, table);
                    let mut pc = [0u8; 32];
                    pc[0..8].copy_from_slice(&a_bda.to_le_bytes());
                    pc[8..16].copy_from_slice(&b_bda.to_le_bytes());
                    pc[16..24].copy_from_slice(&tbl.to_le_bytes());
                    pc[24..28].copy_from_slice(&count.to_le_bytes());
                    pc[28..32].copy_from_slice(&(dwords | 0x100).to_le_bytes());
                    dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
                    dev.cmd_dispatch(cmd, (count * dwords).div_ceil(64), 1, 1);
                }
            }
            let to_copy = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&to_copy),
            );
            dev.cmd_copy_buffer(
                cmd,
                b_buf,
                dst,
                &[vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: dst_off,
                    size: len,
                }],
            );
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
        });
        self.free_bda_buffer(a);
        self.free_bda_buffer(b);
        result
    }

    /// [`Self::upload_image_detiled_gpu`] without waiting: the detile and
    /// copy run on the main queue while the title keeps recording. Works with
    /// or without a dedicated transfer queue (the copy engine cannot run
    /// compute). `img` must be new and unused until [`Self::finish_upload`].
    pub fn upload_image_detiled_gpu_async(
        &self,
        img: &GpuImage,
        src: &[u8],
        jobs: &[GpuDetileJob],
        tight_len: usize,
        block: u32,
    ) -> Result<PendingUpload, GpuError> {
        let _gpu_label = crate::gpu_times::label_named("upload_image_detiled_gpu_async");
        validate_detile_jobs(jobs, src.len(), tight_len)?;
        validate_detile_dispatch_limits(jobs, self.max_workgroup_count)?;
        let (hash, words) = detile_spv();
        let pipeline = self.pipeline_for_now_hashed(hash, words)?;
        let regions = copy_regions(img, tight_len, block);
        let staging = self.detile_staging(src)?;
        let tight = match self.alloc_vram_bda_buffer(tight_len.max(16) as u64, &[]) {
            Ok(b) => b,
            Err(e) => {
                self.retire_staging(staging);
                return Err(e);
            }
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect_of(img.format))
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        let layout = self.pipe_layout;
        // SAFETY: a command buffer from the main pool (under its lock) and a
        // submission to the main queue (under its lock); both are released in
        // `finish_upload` after the fence signals.
        let submitted = unsafe {
            let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            (|| -> Result<(vk::CommandBuffer, vk::Fence), vk::Result> {
                let cmd = self.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )?[0];
                let fence = self
                    .device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .and_then(|()| {
                        record_detile_upload(
                            &self.device,
                            cmd,
                            layout,
                            pipeline,
                            img,
                            staging.bda(),
                            tight.bda,
                            tight.buffer,
                            jobs,
                            &regions,
                        );
                        self.device.end_command_buffer(cmd)
                    })
                    .and_then(|()| {
                        self.device
                            .create_fence(&vk::FenceCreateInfo::default(), None)
                    });
                let fence = match fence {
                    Ok(f) => f,
                    Err(e) => {
                        self.device.free_command_buffers(self.cmd_pool, &[cmd]);
                        return Err(e);
                    }
                };
                let cmds = [cmd];
                let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
                let res = {
                    let _queue = self.lock_queue();
                    self.device.queue_submit(self.queue, &submit, fence)
                };
                if let Err(e) = res {
                    self.device.destroy_fence(fence, None);
                    self.device.free_command_buffers(self.cmd_pool, &[cmd]);
                    return Err(e);
                }
                Ok((cmd, fence))
            })()
        };
        let (cmd, fence) = match submitted {
            Ok(v) => v,
            Err(e) => {
                self.retire_staging(staging);
                self.free_bda_buffer(tight);
                return Err(e.into());
            }
        };
        crate::perf::upload_bytes(src.len() as u64);
        let bytes = staging.size() + tight.size;
        Ok(PendingUpload {
            ticket: self
                .upload_retirement
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .submitted(),
            fence,
            cmd,
            staging,
            image: img.image,
            range,
            engine: UploadEngine::Compute { tight },
            started: std::time::Instant::now(),
            bytes,
        })
    }

    /// Level 0 of a single-slice image as tightly packed rows of `bytes` total.
    pub fn read_image(&self, img: &GpuImage, bytes: usize) -> Result<Vec<u8>, GpuError> {
        self.read_image_levels(img, bytes, 1)
    }

    /// One texel of a colour image's first level, `bytes` wide.
    pub fn read_texel(
        &self,
        img: &GpuImage,
        [x, y]: [u32; 2],
        bytes: usize,
    ) -> Result<Vec<u8>, GpuError> {
        if x >= img.width || y >= img.height {
            return Ok(Vec::new());
        }
        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            });
        self.read_image_regions(img, bytes, &[copy])
    }

    /// The image's levels and slices in [`Self::upload_image_levels`]'s
    /// layout, `bytes` total.
    pub fn read_image_levels(
        &self,
        img: &GpuImage,
        bytes: usize,
        block: u32,
    ) -> Result<Vec<u8>, GpuError> {
        if let Some(stencil_offset) = packed_stencil_offset(img.format) {
            let layout = PackedDepthStencil::new(img, bytes, stencil_offset);
            let planes = self.read_image_regions(img, layout.plane_bytes, &layout.copies)?;
            let mut packed = vec![0; bytes];
            layout.pack(&planes, &mut packed);
            return Ok(packed);
        }
        let regions = copy_regions(img, bytes, block);
        // Nothing fits: zeros nobody copied would pass for the image's texels.
        if regions.is_empty() {
            return Err(GpuError::Unsupported(
                "an image read shorter than its first level",
            ));
        }
        self.read_image_regions(img, bytes, &regions)
    }

    /// [`Self::read_image_levels`] for several images in one submission
    /// and one wait: `(image, bytes, block)` each, the packed levels back
    /// in order (`None` for an image this path cannot read: packed
    /// depth/stencil, which the caller reads alone).
    pub fn read_images_levels(
        &self,
        imgs: &[(&GpuImage, usize, u32)],
    ) -> Result<Vec<Option<Vec<u8>>>, GpuError> {
        let mut offsets = Vec::with_capacity(imgs.len());
        let mut total = 0u64;
        for &(img, bytes, _) in imgs {
            if packed_stencil_offset(img.format).is_some() {
                offsets.push(None);
                continue;
            }
            offsets.push(Some(total));
            total = (total + bytes as u64).next_multiple_of(16);
        }
        if total == 0 {
            return Ok(vec![None; imgs.len()]);
        }
        let staging = self.alloc_readback_buffer(total.max(4))?;
        let buffer = staging.buffer;
        let result = self.one_shot(|dev, cmd| unsafe {
            for (&(img, bytes, block), off) in imgs.iter().zip(&offsets) {
                let Some(off) = *off else { continue };
                barrier_image(
                    dev,
                    cmd,
                    img,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                );
                let mut regions = copy_regions(img, bytes, block);
                for r in &mut regions {
                    r.buffer_offset += off;
                }
                if !regions.is_empty() {
                    dev.cmd_copy_image_to_buffer(
                        cmd,
                        img.image,
                        vk::ImageLayout::GENERAL,
                        buffer,
                        &regions,
                    );
                }
            }
        });
        let out = result.map(|()| {
            imgs.iter()
                .zip(&offsets)
                .map(|(&(_, bytes, _), off)| {
                    // SAFETY: the copies above finished (one_shot waits).
                    off.map(|o| unsafe {
                        staging.as_slice::<u8>(total as usize)[o as usize..o as usize + bytes]
                            .to_vec()
                    })
                })
                .collect()
        });
        self.free_readback_buffer(staging);
        out
    }

    /// `len` bytes of `buffer` at `offset`, copied back once the GPU work
    /// recorded so far has run (diagnostics; flushes this thread's batch
    /// and waits).
    pub fn read_buffer_region(
        &self,
        buffer: vk::Buffer,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>, GpuError> {
        self.flush_batch()?;
        let staging = self.alloc_readback_buffer(len.max(4))?;
        let dst = staging.buffer;
        let result = self.one_shot(|dev, cmd| unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            dev.cmd_copy_buffer(
                cmd,
                buffer,
                dst,
                &[vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: 0,
                    size: len,
                }],
            );
        });
        // SAFETY: the copy above finished (one_shot waits).
        let out = result.map(|()| unsafe { staging.as_slice::<u8>(len as usize).to_vec() });
        self.free_readback_buffer(staging);
        out
    }

    fn read_image_regions(
        &self,
        img: &GpuImage,
        bytes: usize,
        regions: &[vk::BufferImageCopy],
    ) -> Result<Vec<u8>, GpuError> {
        let staging = self.alloc_readback_buffer(bytes.max(4) as u64)?;
        let buffer = staging.buffer;
        let result = self.one_shot(|dev, cmd| unsafe {
            barrier_image(
                dev,
                cmd,
                img,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
            );
            if !regions.is_empty() {
                dev.cmd_copy_image_to_buffer(
                    cmd,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    buffer,
                    regions,
                );
            }
        });
        // SAFETY: the copy above finished (one_shot waits).
        let out = result.map(|()| unsafe { staging.as_slice::<u8>(bytes).to_vec() });
        self.free_readback_buffer(staging);
        out
    }

    /// Fills every level and slice of `img` with one clear value
    /// (`vkCmdClearColorImage` / `vkCmdClearDepthStencilImage`).
    pub fn clear_image(
        &self,
        img: &GpuImage,
        color: [u32; 4],
        depth: f32,
        stencil: u32,
    ) -> Result<(), GpuError> {
        self.clear_image_aspects(img, true, true, color, depth, stencil)
    }

    /// Fills every level and slice of `img` for only the requested depth/stencil
    /// aspects (or color), preserving any untouched aspect on partial clears.
    pub fn clear_image_aspects(
        &self,
        img: &GpuImage,
        clear_depth: bool,
        clear_stencil: bool,
        color: [u32; 4],
        depth: f32,
        stencil: u32,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("clear_image_aspects");
        let full_aspect = aspect_of(img.format);
        let clear_aspect = if full_aspect == vk::ImageAspectFlags::COLOR {
            full_aspect
        } else {
            let mut m = vk::ImageAspectFlags::empty();
            if clear_depth {
                m |= vk::ImageAspectFlags::DEPTH;
            }
            if clear_stencil {
                m |= vk::ImageAspectFlags::STENCIL;
            }
            m & full_aspect
        };
        if clear_aspect.is_empty() {
            return Ok(());
        }
        let partial = clear_aspect != full_aspect;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(clear_aspect)
            .level_count(img.mips)
            .layer_count(img.shape.layers());
        self.one_shot(|dev, cmd| unsafe {
            // Full clears replace every subresource; partial depth-only or
            // stencil-only clears must preserve the untouched aspect.
            barrier_image_before_clear(dev, cmd, img, partial);
            if clear_aspect == vk::ImageAspectFlags::COLOR {
                dev.cmd_clear_color_image(
                    cmd,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue { uint32: color },
                    &[range],
                );
            } else {
                dev.cmd_clear_depth_stencil_image(
                    cmd,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearDepthStencilValue { depth, stencil },
                    &[range],
                );
            }
            barrier_image_after_clear(dev, cmd, img);
        })
    }

    /// Copies mip level 0 of `src` into mip level 0 of `dst` on the GPU.
    /// Both images must have matching dimensions, format, and layer count.
    pub fn copy_image_level0(&self, src: &GpuImage, dst: &GpuImage) -> Result<(), GpuError> {
        self.copy_image_subresource(src, 0, 0, dst, 0, 0, src.shape.layers())
    }

    /// Copies mip `mip` (depth plane only for depth-stencil images) from a
    /// `GENERAL`-layout `GpuImage` into a linear buffer on the GPU with no CPU
    /// stall. Safe to invoke inside [`ComputeRunner::deferrable`].
    pub fn copy_image_to_bda_buffer(
        &self,
        src: &GpuImage,
        dst: vk::Buffer,
        dst_offset: u64,
        mip: u32,
        layer_count: u32,
    ) -> Result<(), GpuError> {
        let raw_aspect = aspect_of(src.format);
        let aspect = if raw_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            raw_aspect
        };
        self.copy_plane_to_bda_buffer(src, aspect, dst, dst_offset, mip, layer_count)
    }

    /// [`Self::copy_image_to_bda_buffer`] of the plane `aspect` (the stencil:
    /// a byte a pixel).
    pub fn copy_plane_to_bda_buffer(
        &self,
        src: &GpuImage,
        aspect: vk::ImageAspectFlags,
        dst: vk::Buffer,
        dst_offset: u64,
        mip: u32,
        layer_count: u32,
    ) -> Result<(), GpuError> {
        let w = (src.width >> mip).max(1);
        let h = (src.height >> mip).max(1);
        let depth = match src.shape {
            ImageShape::D3 { depth } => (depth >> mip).max(1),
            _ => 1,
        };
        let region = vk::BufferImageCopy::default()
            .buffer_offset(dst_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(0)
                    .layer_count(layer_count.max(1)),
            )
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth,
            });
        self.one_shot(|dev, cmd| unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            dev.cmd_copy_image_to_buffer(cmd, src.image, vk::ImageLayout::GENERAL, dst, &[region]);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Copies a linear buffer back into mip `mip` of a `GENERAL`-layout
    /// `GpuImage` on the GPU with no CPU stall. Safe to invoke inside
    /// [`ComputeRunner::deferrable`].
    pub fn copy_bda_buffer_to_image(
        &self,
        src: vk::Buffer,
        src_offset: u64,
        dst: &GpuImage,
        mip: u32,
        layer_count: u32,
    ) -> Result<(), GpuError> {
        let raw_aspect = aspect_of(dst.format);
        let aspect = if raw_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            raw_aspect
        };
        let w = (dst.width >> mip).max(1);
        let h = (dst.height >> mip).max(1);
        let depth = match dst.shape {
            ImageShape::D3 { depth } => (depth >> mip).max(1),
            _ => 1,
        };
        let region = vk::BufferImageCopy::default()
            .buffer_offset(src_offset)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(0)
                    .layer_count(layer_count.max(1)),
            )
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth,
            });
        self.one_shot(|dev, cmd| unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            dev.cmd_copy_buffer_to_image(cmd, src, dst.image, vk::ImageLayout::GENERAL, &[region]);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Copies one mip level and layer range from `src` to `dst` on the GPU.
    /// Both images must have matching aspect, compatible texel block size, and
    /// matching mip-level dimensions.
    pub fn copy_image_subresource(
        &self,
        src: &GpuImage,
        src_mip: u32,
        src_layer: u32,
        dst: &GpuImage,
        dst_mip: u32,
        dst_layer: u32,
        layer_count: u32,
    ) -> Result<(), GpuError> {
        let src_aspect = aspect_of(src.format);
        let dst_aspect = aspect_of(dst.format);
        let sw = (src.width >> src_mip).max(1);
        let sh = (src.height >> src_mip).max(1);
        let dw = (dst.width >> dst_mip).max(1);
        let dh = (dst.height >> dst_mip).max(1);
        if src_aspect != dst_aspect
            || sw != dw
            || sh != dh
            || layer_count == 0
            || src_mip >= src.mips
            || dst_mip >= dst.mips
            || src_layer.saturating_add(layer_count) > src.shape.layers()
            || dst_layer.saturating_add(layer_count) > dst.shape.layers()
            || !formats_copy_compatible(src.format, dst.format)
        {
            return Err(GpuError::Unsupported(
                "copy_image_subresource requires matching dimensions, aspect, compatible formats, and valid subresources",
            ));
        }
        let src_range = vk::ImageSubresourceRange::default()
            .aspect_mask(src_aspect)
            .base_mip_level(src_mip)
            .level_count(1)
            .base_array_layer(src_layer)
            .layer_count(layer_count);
        let dst_range = vk::ImageSubresourceRange::default()
            .aspect_mask(dst_aspect)
            .base_mip_level(dst_mip)
            .level_count(1)
            .base_array_layer(dst_layer)
            .layer_count(layer_count);
        let src_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(src_aspect)
            .mip_level(src_mip)
            .base_array_layer(src_layer)
            .layer_count(layer_count);
        let dst_sub = vk::ImageSubresourceLayers::default()
            .aspect_mask(dst_aspect)
            .mip_level(dst_mip)
            .base_array_layer(dst_layer)
            .layer_count(layer_count);
        let region = vk::ImageCopy::default()
            .src_subresource(src_sub)
            .dst_subresource(dst_sub)
            .extent(vk::Extent3D {
                width: sw,
                height: sh,
                depth: match src.shape {
                    ImageShape::D3 { depth } => (depth >> src_mip).max(1),
                    _ => 1,
                },
            });
        // Both images stay in GENERAL, the layout every cached image is
        // kept in, which a copy accepts: one memory barrier on each side
        // instead of four layout changes, each a full barrier (and on AMD
        // possibly a decompression of the drawn image).
        let _ = (src_range, dst_range);
        self.one_shot(|dev, cmd| unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                )];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            dev.cmd_copy_image(
                cmd,
                src.image,
                vk::ImageLayout::GENERAL,
                dst.image,
                vk::ImageLayout::GENERAL,
                &[region],
            );
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Deferred GPU-only cross-aspect copy (e.g. `D16_UNORM <-> R16_UNORM`,
    /// `D32_SFLOAT <-> R32_SFLOAT`) via a pooled staging buffer, avoiding
    /// synchronous CPU readback/retile stalls.
    pub fn copy_image_cross_aspect(
        &self,
        src: &GpuImage,
        dst: &GpuImage,
        layer_count: u32,
    ) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("copy_image_cross_aspect");
        let Some(bpe) = formats_cross_aspect_compatible(src.format, dst.format) else {
            return Err(GpuError::Unsupported(
                "copy_image_cross_aspect: incompatible formats",
            ));
        };
        if src.width != dst.width
            || src.height != dst.height
            || layer_count == 0
            || layer_count > src.shape.layers()
            || layer_count > dst.shape.layers()
        {
            return Err(GpuError::Unsupported(
                "copy_image_cross_aspect: mismatched dimensions or layers",
            ));
        }
        let total = u64::from(src.width) * u64::from(src.height) * u64::from(layer_count) * bpe;
        // On the card: in the computer's memory every pixel crossed the bus
        // twice.
        let mut kept = self.widen_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let staging = self.card_scratch(&mut kept[0], total)?;
        let src_aspect = aspect_of(src.format);
        let dst_aspect = aspect_of(dst.format);
        let src_range = vk::ImageSubresourceRange::default()
            .aspect_mask(src_aspect)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(layer_count);
        let dst_range = vk::ImageSubresourceRange::default()
            .aspect_mask(dst_aspect)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(layer_count);
        let extent = vk::Extent3D {
            width: src.width,
            height: src.height,
            depth: 1,
        };
        // A copy names one aspect: a depth-stencil image moves its depth
        // (the 32-bit float plane a colour view of it reads); its stencil
        // stays as it is. Barriers still cover every aspect.
        let one_aspect = |a: vk::ImageAspectFlags| {
            if a.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else {
                a
            }
        };
        let (src_copy_aspect, dst_copy_aspect) = (one_aspect(src_aspect), one_aspect(dst_aspect));
        let src_copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(src_copy_aspect)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(layer_count),
            )
            .image_extent(extent);
        let dst_copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(dst_copy_aspect)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(layer_count),
            )
            .image_extent(extent);
        let res = self.one_shot(|dev, cmd| unsafe {
            barrier_range(
                dev,
                cmd,
                src.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_range,
            );
            dev.cmd_copy_image_to_buffer(
                cmd,
                src.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer,
                &[src_copy],
            );
            let buf_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&buf_barrier),
            );
            barrier_range(
                dev,
                cmd,
                dst.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                dst_range,
            );
            dev.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                dst.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[dst_copy],
            );
            barrier_range(
                dev,
                cmd,
                src.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                src_range,
            );
            barrier_range(
                dev,
                cmd,
                dst.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                dst_range,
            );
            scratch_barrier(dev, cmd);
        });
        res
    }

    pub fn destroy_image(&self, img: GpuImage) {
        // A batched submission may still use it: destroyed when that is done.
        if let Some(img) = self.keep_image_while_pending(img) {
            self.destroy_image_now(img);
        }
    }

    /// Destroys an image no recorded or running work uses, recycling it into
    /// [`ComputeRunner::image_spares`] when eligible.
    pub(crate) fn destroy_image_now(&self, mut img: GpuImage) {
        // Its other-encoding and swizzled views go first (the image and
        // memory are this one's).
        for twin in [img.twin.take(), img.swizzled.take()].into_iter().flatten() {
            let views = std::iter::once(twin.view)
                .chain(twin.alt_views.iter().copied().flatten())
                .collect::<Vec<_>>();
            self.forget_descriptors(
                &views
                    .iter()
                    .map(|&v| ash::vk::Handle::as_raw(v))
                    .collect::<Vec<_>>(),
            );
            for v in views {
                // SAFETY: no submission uses it (as for the image below).
                unsafe { self.device.destroy_image_view(v, None) };
            }
        }
        let views = [Some(img.view), img.depth_stencil_attachment_view]
            .into_iter()
            .chain(img.alt_views.iter().copied())
            .chain(img.block_views.iter().copied())
            .chain(img.atomic_views.iter().copied())
            .flatten()
            .map(|v| ash::vk::Handle::as_raw(v))
            .collect::<Vec<_>>();
        self.forget_descriptors(&views);
        let recyclable = !self.is_device_lost()
            && img.block_views.iter().all(Option::is_none)
            && img.atomic_views.iter().all(Option::is_none);
        if recyclable {
            let key = ImageSpareKey::from_image(&img);
            let bytes =
                estimate_image_bytes(img.format, img.width, img.height, img.shape, img.mips);
            let evicted = self
                .image_spares
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .put(key, img, bytes, std::time::Instant::now());
            for old in evicted {
                self.destroy_image_raw(old);
            }
            return;
        }
        self.destroy_image_raw_after_forget(img);
    }

    /// Unconditionally destroys an image and all its views/memory without recycling.
    pub(crate) fn destroy_image_raw(&self, mut img: GpuImage) {
        for twin in [img.twin.take(), img.swizzled.take()].into_iter().flatten() {
            let views = std::iter::once(twin.view)
                .chain(twin.alt_views.iter().copied().flatten())
                .collect::<Vec<_>>();
            self.forget_descriptors(
                &views
                    .iter()
                    .map(|&v| ash::vk::Handle::as_raw(v))
                    .collect::<Vec<_>>(),
            );
            for v in views {
                // SAFETY: no submission uses it (as for the image below).
                unsafe { self.device.destroy_image_view(v, None) };
            }
        }
        let views = [Some(img.view), img.depth_stencil_attachment_view]
            .into_iter()
            .chain(img.alt_views.iter().copied())
            .chain(img.block_views.iter().copied())
            .chain(img.atomic_views.iter().copied())
            .flatten()
            .map(|v| ash::vk::Handle::as_raw(v))
            .collect::<Vec<_>>();
        self.forget_descriptors(&views);
        self.destroy_image_raw_after_forget(img);
    }

    fn destroy_image_raw_after_forget(&self, img: GpuImage) {
        // SAFETY: no submission uses it (all submissions are waited on).
        unsafe {
            if let Some(view) = img.depth_stencil_attachment_view {
                self.device.destroy_image_view(view, None);
            }
            for v in img.alt_views.into_iter().flatten() {
                self.device.destroy_image_view(v, None);
            }
            for v in img
                .block_views
                .into_iter()
                .chain(img.atomic_views)
                .flatten()
            {
                self.device.destroy_image_view(v, None);
            }
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.image, None);
        }
        self.free_image_memory(img.memory, img.pooled_slot);
    }

    /// A sampler for an S#, with guest anisotropy bounded by the device and
    /// user settings. A depth comparison function makes a comparison sampler.
    pub fn create_sampler(&self, s: &SamplerDescriptor) -> Result<vk::Sampler, GpuError> {
        let mirror_once = self.sampler_mirror_clamp_to_edge;
        // Sanitize NaN/Inf/negative LODs & bias.
        let min_lod = if s.min_lod.is_finite() {
            s.min_lod.max(0.0)
        } else {
            0.0
        };
        let (mip_mode, raw_max_lod) = match s.mip {
            None => (vk::SamplerMipmapMode::NEAREST, 0.25), // base level only
            Some(Filter::Point) => (vk::SamplerMipmapMode::NEAREST, s.max_lod),
            Some(Filter::Linear) => (vk::SamplerMipmapMode::LINEAR, s.max_lod),
        };
        let max_lod = if raw_max_lod.is_finite() {
            raw_max_lod.max(min_lod)
        } else {
            vk::LOD_CLAMP_NONE.max(min_lod)
        };
        let (max_aniso, raw_bias) = sampler_filter_limits(
            s,
            self.sampler_anisotropy_limit
                .min(crate::descriptors::max_anisotropy_cap() as f32),
            self.sampler_lod_bias_limit,
            crate::descriptors::min_anisotropy_floor(),
            crate::descriptors::material_mip_lod_bias(),
        );
        let mip_bias = if raw_bias.is_finite() {
            raw_bias.clamp(-self.sampler_lod_bias_limit, self.sampler_lod_bias_limit)
        } else {
            0.0
        };
        let mut ci = vk::SamplerCreateInfo::default()
            .mag_filter(filter(s.mag))
            .min_filter(filter(s.min))
            .mipmap_mode(mip_mode)
            .address_mode_u(clamp_mode(s.clamp[0], mirror_once))
            .address_mode_v(clamp_mode(s.clamp[1], mirror_once))
            .address_mode_w(clamp_mode(s.clamp[2], mirror_once))
            .mip_lod_bias(mip_bias)
            .anisotropy_enable(max_aniso > 1.0)
            .max_anisotropy(max_aniso)
            .min_lod(min_lod)
            .max_lod(max_lod)
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        if let Some(func) = s.compare {
            ci = ci
                .compare_enable(true)
                .compare_op(vk::CompareOp::from_raw(i32::from(func)));
        }
        // SAFETY: plain object creation.
        Ok(unsafe { self.device.create_sampler(&ci, None)? })
    }
}

/// Integer vs float sampler border color tagging + `VK_EXT_custom_border_color`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SamplerBorderKind {
    FloatTransparentBlack,
    IntTransparentBlack,
    FloatOpaqueBlack,
    IntOpaqueBlack,
    FloatOpaqueWhite,
    IntOpaqueWhite,
    CustomFloat([f32; 4]),
    CustomInt([i32; 4]),
}

impl ComputeRunner {
    /// Creates a sampler with explicit integer vs float border color tagging and
    /// `VK_EXT_custom_border_color` support when custom colors are requested.
    pub fn create_sampler_with_border(
        &self,
        s: &SamplerDescriptor,
        border: SamplerBorderKind,
    ) -> Result<vk::Sampler, GpuError> {
        let mirror_once = self.sampler_mirror_clamp_to_edge;
        let (mip_mode, max_lod) = match s.mip {
            None => (vk::SamplerMipmapMode::NEAREST, 0.25),
            Some(Filter::Point) => (vk::SamplerMipmapMode::NEAREST, s.max_lod),
            Some(Filter::Linear) => (vk::SamplerMipmapMode::LINEAR, s.max_lod),
        };
        let max_aniso = match s.max_aniso {
            0 => 1.0,
            n => f32::from(n).min(self.sampler_anisotropy_limit).max(1.0),
        };
        let mip_bias = s
            .lod_bias
            .clamp(-self.sampler_lod_bias_limit, self.sampler_lod_bias_limit);
        let border_color = match border {
            SamplerBorderKind::FloatTransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            SamplerBorderKind::IntTransparentBlack => vk::BorderColor::INT_TRANSPARENT_BLACK,
            SamplerBorderKind::FloatOpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            SamplerBorderKind::IntOpaqueBlack => vk::BorderColor::INT_OPAQUE_BLACK,
            SamplerBorderKind::FloatOpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            SamplerBorderKind::IntOpaqueWhite => vk::BorderColor::INT_OPAQUE_WHITE,
            SamplerBorderKind::CustomFloat(_) => vk::BorderColor::FLOAT_CUSTOM_EXT,
            SamplerBorderKind::CustomInt(_) => vk::BorderColor::INT_CUSTOM_EXT,
        };
        let mut custom_info = match border {
            SamplerBorderKind::CustomFloat(c) => Some(
                vk::SamplerCustomBorderColorCreateInfoEXT::default()
                    .custom_border_color(vk::ClearColorValue { float32: c })
                    .format(vk::Format::UNDEFINED),
            ),
            SamplerBorderKind::CustomInt(c) => Some(
                vk::SamplerCustomBorderColorCreateInfoEXT::default()
                    .custom_border_color(vk::ClearColorValue { int32: c })
                    .format(vk::Format::UNDEFINED),
            ),
            _ => None,
        };
        let mut ci = vk::SamplerCreateInfo::default()
            .mag_filter(filter(s.mag))
            .min_filter(filter(s.min))
            .mipmap_mode(mip_mode)
            .address_mode_u(clamp_mode(s.clamp[0], mirror_once))
            .address_mode_v(clamp_mode(s.clamp[1], mirror_once))
            .address_mode_w(clamp_mode(s.clamp[2], mirror_once))
            .mip_lod_bias(mip_bias)
            .anisotropy_enable(max_aniso > 1.0)
            .max_anisotropy(max_aniso)
            .min_lod(s.min_lod)
            .max_lod(max_lod.max(s.min_lod))
            .border_color(border_color);
        if let Some(func) = s.compare {
            ci = ci
                .compare_enable(true)
                .compare_op(vk::CompareOp::from_raw(i32::from(func)));
        }
        if let Some(ref mut custom) = custom_info {
            ci = ci.push_next(custom);
        }
        Ok(unsafe { self.device.create_sampler(&ci, None)? })
    }

    /// Copies an image region with raw Vulkan driver workarounds:
    /// - BC edge-block mismatched-extent scratch buffer routing
    /// - Cross-format depth copy scratch buffer routing
    /// - Separate `DEPTH` and `STENCIL` `vkCmdCopyImage` per aspect with transfer barrier
    pub fn copy_image_with_workarounds(
        &self,
        src: &GpuImage,
        dst: &GpuImage,
        src_mip: u32,
        dst_mip: u32,
        extent: vk::Extent3D,
    ) -> Result<(), GpuError> {
        let src_mip_w = (src.width >> src_mip).max(1);
        let src_mip_h = (src.height >> src_mip).max(1);
        let dst_mip_w = (dst.width >> dst_mip).max(1);
        let dst_mip_h = (dst.height >> dst_mip).max(1);
        let use_scratch = needs_bc_edge_scratch(
            src.format,
            vk::Extent3D {
                width: src_mip_w,
                height: src_mip_h,
                depth: 1,
            },
            vk::Extent3D {
                width: dst_mip_w,
                height: dst_mip_h,
                depth: 1,
            },
        ) || needs_cross_format_depth_scratch(src.format, dst.format);

        if use_scratch {
            let bytes =
                ((extent.width as u64) * (extent.height as u64) * (extent.depth as u64) * 16)
                    .max(4096);
            let mut kept = self.widen_scratch.lock().unwrap_or_else(|e| e.into_inner());
            let scratch = self.card_scratch(&mut kept[0], bytes)?;
            let aspect = data_aspect(src.format);
            let res = self.one_shot(|dev, cmd| {
                let to_buf = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: src_mip,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(extent)];
                let to_img = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: data_aspect(dst.format),
                        mip_level: dst_mip,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(extent)];
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cmd,
                        src.image,
                        vk::ImageLayout::GENERAL,
                        scratch.buffer,
                        &to_buf,
                    );
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                    dev.cmd_copy_buffer_to_image(
                        cmd,
                        scratch.buffer,
                        dst.image,
                        vk::ImageLayout::GENERAL,
                        &to_img,
                    );
                    scratch_barrier(dev, cmd);
                }
            });
            return res;
        }

        let aspects: Vec<vk::ImageAspectFlags> = match src.format {
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
                vec![vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL]
            }
            _ => vec![data_aspect(src.format)],
        };
        self.one_shot(|dev, cmd| {
            for (i, &aspect) in aspects.iter().enumerate() {
                if i > 0 {
                    let barrier = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &barrier,
                            &[],
                            &[],
                        );
                    }
                }
                let region = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: src_mip,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: dst_mip,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .extent(extent)];
                unsafe {
                    dev.cmd_copy_image(
                        cmd,
                        src.image,
                        vk::ImageLayout::GENERAL,
                        dst.image,
                        vk::ImageLayout::GENERAL,
                        &region,
                    );
                }
            }
        })
    }
}

impl ComputeRunner {
    pub fn destroy_sampler(&self, s: vk::Sampler) {
        let Some(s) = self.keep_sampler_while_pending(s) else {
            return;
        };
        self.destroy_sampler_now(s);
    }

    /// Destroys a sampler no recorded or running work uses.
    pub(crate) fn destroy_sampler_now(&self, s: vk::Sampler) {
        self.forget_descriptors(&[ash::vk::Handle::as_raw(s)]);
        // SAFETY: no submission uses it.
        unsafe { self.device.destroy_sampler(s, None) };
    }

    /// Records `f` into a one-time command buffer, submits it and waits.
    pub(crate) fn one_shot(
        &self,
        f: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), GpuError> {
        self.one_shot_waiting_on(None, f)
    }

    fn one_shot_waiting_on(
        &self,
        wait: Option<vk::Semaphore>,
        f: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), GpuError> {
        // SAFETY: a command buffer from our pool, recorded into the open batch
        // or submitted and waited on.
        let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { self.record_or_submit(wait, f) }
    }
}

fn detile_spv() -> (u64, &'static [u32]) {
    static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    crate::passes::cached_spirv(&CACHED, strata_runtime_shaders::DETILE_SPV)
}

fn scatter_upload_spv() -> (u64, &'static [u32]) {
    static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    crate::passes::cached_spirv(&CACHED, strata_runtime_shaders::SCATTER_UPLOAD_SPV)
}

fn table_retile_spv() -> (u64, &'static [u32]) {
    static CACHED: std::sync::OnceLock<(u64, Vec<u32>)> = std::sync::OnceLock::new();
    crate::passes::cached_spirv(&CACHED, strata_runtime_shaders::TABLE_RETILE_SPV)
}

/// Computes `stencil_u8[4*i..4*i+4] -> u32[4*i..4*i+4]` (zero-extended raw bits)
/// over packed stencil bytes. Push constants: `s[0..1]` = src BDA, `s[2..3]` =
/// dst BDA, `s[4]` = `word_count` (at least 1; both buffers hold `word_count`
/// entries so tail lanes clamp to `word_count - 1` with zero divergence).
fn stencil_widen_words() -> &'static [u32] {
    static WORDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    WORDS.get_or_init(|| {
        use strata_shader::rdna2::{CmpOp, CmpType};
        use strata_shader::spirv::emit_spirv;
        use strata_shader::ssa::{SsaModule, SsaOp, Stage, Ty};
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Compute;
        let b = 0;
        let src_lo = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(0));
        let src_hi = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(1));
        let src_ptr = m.emit(
            b,
            Ty::U64,
            SsaOp::PackU64 {
                lo: src_lo,
                hi: src_hi,
            },
        );
        let dst_lo = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(2));
        let dst_hi = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(3));
        let dst_ptr = m.emit(
            b,
            Ty::U64,
            SsaOp::PackU64 {
                lo: dst_lo,
                hi: dst_hi,
            },
        );
        let word_count = m.emit(b, Ty::U32, SsaOp::PushConstSgpr(4));
        let c_0 = m.emit(b, Ty::U32, SsaOp::ConstU32(0));
        let c_1 = m.emit(b, Ty::U32, SsaOp::ConstU32(1));
        let c_4 = m.emit(b, Ty::U32, SsaOp::ConstU32(4));
        let c_8 = m.emit(b, Ty::U32, SsaOp::ConstU32(8));
        let c_16 = m.emit(b, Ty::U32, SsaOp::ConstU32(16));
        let c_24 = m.emit(b, Ty::U32, SsaOp::ConstU32(24));
        let c_64 = m.emit(b, Ty::U32, SsaOp::ConstU32(64));
        let c_ff = m.emit(b, Ty::U32, SsaOp::ConstU32(0xFF));
        let wg_x = m.emit(b, Ty::U32, SsaOp::GroupId(0));
        let tid = m.emit(b, Ty::U32, SsaOp::LocalThreadIndex);
        let base_idx = m.emit(b, Ty::U32, SsaOp::MulU32(wg_x, c_64));
        let raw_idx = m.emit(b, Ty::U32, SsaOp::AddU32(base_idx, tid));
        let last_idx = m.emit(b, Ty::U32, SsaOp::SubU32(word_count, c_1));
        let oob = m.emit(
            b,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Ge,
                ty: CmpType::U32,
                a: raw_idx,
                b: word_count,
            },
        );
        let idx = m.emit(
            b,
            Ty::U32,
            SsaOp::SelectU32 {
                cond: oob,
                t: last_idx,
                f: raw_idx,
            },
        );
        let src_off32 = m.emit(b, Ty::U32, SsaOp::MulU32(idx, c_4));
        let src_off64 = m.emit(
            b,
            Ty::U64,
            SsaOp::PackU64 {
                lo: src_off32,
                hi: c_0,
            },
        );
        let rptr = m.emit(b, Ty::U64, SsaOp::AddU64(src_ptr, src_off64));
        let packed = m.emit(
            b,
            Ty::U32,
            SsaOp::BdaLoad {
                addr: rptr,
                byte_offset: 0,
                count: 1,
            },
        );
        let b0 = m.emit(b, Ty::U32, SsaOp::AndU32(packed, c_ff));
        let s1 = m.emit(b, Ty::U32, SsaOp::LshrU32(packed, c_8));
        let b1 = m.emit(b, Ty::U32, SsaOp::AndU32(s1, c_ff));
        let s2 = m.emit(b, Ty::U32, SsaOp::LshrU32(packed, c_16));
        let b2 = m.emit(b, Ty::U32, SsaOp::AndU32(s2, c_ff));
        let s3 = m.emit(b, Ty::U32, SsaOp::LshrU32(packed, c_24));
        let b3 = m.emit(b, Ty::U32, SsaOp::AndU32(s3, c_ff));
        let dst_off32 = m.emit(b, Ty::U32, SsaOp::MulU32(idx, c_16));
        let dst_off64 = m.emit(
            b,
            Ty::U64,
            SsaOp::PackU64 {
                lo: dst_off32,
                hi: c_0,
            },
        );
        let wptr = m.emit(b, Ty::U64, SsaOp::AddU64(dst_ptr, dst_off64));
        m.emit(
            b,
            Ty::U32,
            SsaOp::BdaStore {
                addr: wptr,
                byte_offset: 0,
                values: vec![b0, b1, b2, b3],
            },
        );
        emit_spirv(&m)
    })
}

/// Computes `u16[2*i..2*i+2] -> f32[2*i..2*i+2]`, each step times the float
/// nearest 1/65535 the title's tiled-lighting vertex shaders use
/// ([`crate::texture`] `Repack::Unorm16Depth`), so EQUAL holds bit for bit.
/// Push constants as in [`stencil_widen_words`].
fn unorm16_depth_words() -> &'static [u32] {
    static WORDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    WORDS.get_or_init(|| {
        use strata_shader::rdna2::{CmpOp, CmpType};
        use strata_shader::ssa::{SsaModule, SsaOp, Stage, Ty};
        let mut m = SsaModule::new([64, 1, 1]);
        m.stage = Stage::Compute;
        let mut u = |op| m.emit(0, Ty::U32, op);
        let [src_lo, src_hi, dst_lo, dst_hi, count] =
            [0, 1, 2, 3, 4].map(|i| u(SsaOp::PushConstSgpr(i)));
        let [c_0, c_1, c_4, c_8, c_16, c_64, c_ffff] =
            [0, 1, 4, 8, 16, 64, 0xffff].map(|v| u(SsaOp::ConstU32(v)));
        let group = u(SsaOp::GroupId(0));
        let lane = u(SsaOp::LocalThreadIndex);
        let first = u(SsaOp::MulU32(group, c_64));
        let raw = u(SsaOp::AddU32(first, lane));
        let last = u(SsaOp::SubU32(count, c_1));
        let past = m.emit(
            0,
            Ty::Bool,
            SsaOp::Cmp {
                op: CmpOp::Ge,
                ty: CmpType::U32,
                a: raw,
                b: count,
            },
        );
        let mut u = |op| m.emit(0, Ty::U32, op);
        let i = u(SsaOp::SelectU32 {
            cond: past,
            t: last,
            f: raw,
        });
        let src_off = u(SsaOp::MulU32(i, c_4));
        let dst_off = u(SsaOp::MulU32(i, c_8));
        let mut at = |lo, hi, off| {
            let base = m.emit(0, Ty::U64, SsaOp::PackU64 { lo, hi });
            let off = m.emit(0, Ty::U64, SsaOp::PackU64 { lo: off, hi: c_0 });
            m.emit(0, Ty::U64, SsaOp::AddU64(base, off))
        };
        let from = at(src_lo, src_hi, src_off);
        let to = at(dst_lo, dst_hi, dst_off);
        let mut u = |op| m.emit(0, Ty::U32, op);
        let word = u(SsaOp::BdaLoad {
            addr: from,
            byte_offset: 0,
            count: 1,
        });
        let steps = [
            u(SsaOp::AndU32(word, c_ffff)),
            u(SsaOp::LshrU32(word, c_16)),
        ];
        let step = m.emit(0, Ty::F32, SsaOp::ConstF32(0x3780_0080));
        let values = steps
            .map(|s| {
                let f = m.emit(0, Ty::F32, SsaOp::CvtF32U32(s));
                let d = m.emit(0, Ty::F32, SsaOp::MulF32(f, step));
                m.emit(0, Ty::U32, SsaOp::BitcastF32ToU32(d))
            })
            .to_vec();
        m.emit(
            0,
            Ty::U32,
            SsaOp::BdaStore {
                addr: to,
                byte_offset: 0,
                values,
            },
        );
        strata_shader::spirv::emit_spirv(&m)
    })
}

/// Records `detile.slang` over `jobs` (reading `src_bda`, writing the tight
/// VRAM buffer), then the tight-buffer-to-image copy, leaving `img` in
/// `GENERAL`. Prior host and shader writes to `src_bda` are made visible.
#[allow(clippy::too_many_arguments)]
unsafe fn record_detile_upload(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    img: &GpuImage,
    src_bda: u64,
    tight_bda: u64,
    tight_buf: vk::Buffer,
    jobs: &[GpuDetileJob],
    regions: &[vk::BufferImageCopy],
) {
    unsafe {
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::HOST_WRITE | vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ)];
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        for j in jobs {
            let mut pc = [0u8; 32];
            pc[0..8].copy_from_slice(&(src_bda + j.src_offset).to_le_bytes());
            pc[8..16].copy_from_slice(&(tight_bda + j.dst_offset).to_le_bytes());
            pc[16..20].copy_from_slice(&j.width.to_le_bytes());
            pc[20..24].copy_from_slice(&j.height.to_le_bytes());
            pc[24..28].copy_from_slice(&j.bpp.to_le_bytes());
            pc[28..32].copy_from_slice(&j.mode.to_le_bytes());
            dev.cmd_push_constants(cmd, layout, crate::layout::PUSH_STAGES, 0, &pc);
            dev.cmd_dispatch(cmd, j.width.div_ceil(8), j.height.div_ceil(8), 1);
        }
        let to_copy = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&to_copy),
        );
        barrier_image(
            dev,
            cmd,
            img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        dev.cmd_copy_buffer_to_image(
            cmd,
            tight_buf,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            regions,
        );
        barrier_image(
            dev,
            cmd,
            img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
        );
    }
}

fn record_image_upload(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: &GpuImage,
    src: vk::Buffer,
    regions: &[vk::BufferImageCopy],
) {
    record_image_upload_from(dev, cmd, image, src, regions, vk::ImageLayout::UNDEFINED);
}

/// [`record_image_upload`] from `old` layout: `GENERAL` keeps what the
/// regions do not cover (`UNDEFINED` may discard it).
fn record_image_upload_from(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: &GpuImage,
    src: vk::Buffer,
    regions: &[vk::BufferImageCopy],
    old: vk::ImageLayout,
) {
    unsafe {
        barrier_image(dev, cmd, image, old, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        if !regions.is_empty() {
            dev.cmd_copy_buffer_to_image(
                cmd,
                src,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            );
        }
        barrier_image(
            dev,
            cmd,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
        );
    }
}

/// Buffer ↔ image regions for the levels `bytes` covers, each level's slices
/// following one another (`block`: 4 for BCn data, else 1).
fn copy_regions(img: &GpuImage, bytes: usize, block: u32) -> Vec<vk::BufferImageCopy> {
    copy_regions_with_bpe(img, bytes, block, element_bytes(img.format))
}

/// Like [`copy_regions`], except `D32_SFLOAT_S8_UINT` uses 4 bytes/texel to
/// match its `DEPTH` aspect plane (without stencil).
fn copy_regions_for_data(img: &GpuImage, bytes: usize, block: u32) -> Vec<vk::BufferImageCopy> {
    let bpe = if img.format == vk::Format::D32_SFLOAT_S8_UINT {
        4
    } else {
        element_bytes(img.format)
    };
    copy_regions_with_bpe(img, bytes, block, bpe)
}

fn copy_regions_with_bpe(
    img: &GpuImage,
    bytes: usize,
    block: u32,
    bpe: usize,
) -> Vec<vk::BufferImageCopy> {
    let aspect = data_aspect(img.format);
    let mut offset = 0usize;
    let mut out = Vec::new();
    for m in 0..img.mips {
        let (w, h) = level_extent(img.width, img.height, m);
        let level = w.div_ceil(block) as usize
            * h.div_ceil(block) as usize
            * bpe
            * img.level_slices(m) as usize;
        if offset + level > bytes {
            break;
        }
        let (layers, depth) = match img.shape {
            ImageShape::D3 { .. } => (1, img.level_slices(m)),
            s => (s.layers(), 1),
        };
        out.push(
            vk::BufferImageCopy::default()
                .buffer_offset(offset as u64)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(m)
                        .layer_count(layers),
                )
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                }),
        );
        offset += level;
    }
    out
}

struct PackedDepthStencil {
    copies: Vec<vk::BufferImageCopy>,
    levels: Vec<(usize, usize, usize, usize)>,
    plane_bytes: usize,
    texel_bytes: usize,
    stencil_offset: usize,
}

/// Returns `true` if a BC image-to-image copy has mismatched edge-clipping extents
/// (e.g., 4x4 box into 3x3 mip) and must route `ImageToBuffer -> scratch -> BufferToImage` (Item 1).
pub fn needs_bc_edge_scratch(
    format: vk::Format,
    src_extent: vk::Extent3D,
    dst_extent: vk::Extent3D,
) -> bool {
    let is_bc = matches!(
        format,
        vk::Format::BC1_RGB_UNORM_BLOCK
            | vk::Format::BC1_RGB_SRGB_BLOCK
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
    );
    is_bc && (src_extent.width != dst_extent.width || src_extent.height != dst_extent.height)
}

/// Splits combined depth+stencil copies into separate per-aspect `vkCmdCopyImage` steps
/// (AMD RX 5700 XT corrupts batched depth+stencil copies, Item 2).
pub fn plan_depth_stencil_aspect_copies(format: vk::Format) -> Vec<vk::ImageAspectFlags> {
    match format {
        vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT
        | vk::Format::D16_UNORM_S8_UINT => {
            vec![vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL]
        }
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 => {
            vec![vk::ImageAspectFlags::DEPTH]
        }
        vk::Format::S8_UINT => vec![vk::ImageAspectFlags::STENCIL],
        _ => vec![vk::ImageAspectFlags::COLOR],
    }
}

/// Returns `true` if a depth copy crosses format families and must go `image -> scratch -> image`
/// to avoid NVIDIA past-end faults (Item 3).
pub fn needs_cross_format_depth_scratch(src: vk::Format, dst: vk::Format) -> bool {
    matches!(
        (src, dst),
        (vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT)
            | (vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT)
            | (vk::Format::D16_UNORM_S8_UINT, vk::Format::D16_UNORM)
            | (vk::Format::D16_UNORM, vk::Format::D16_UNORM_S8_UINT)
            | (
                vk::Format::D24_UNORM_S8_UINT,
                vk::Format::X8_D24_UNORM_PACK32
            )
            | (
                vk::Format::X8_D24_UNORM_PACK32,
                vk::Format::D24_UNORM_S8_UINT
            )
    )
}

/// Converts a 24-bit unsigned normalized depth value (`D24_UNORM`) to `D32_SFLOAT`
/// for AMD/RADV `D24_UNORM_S8_UINT` emulation (Item 4).
#[inline]
pub fn d24_unorm_to_d32_sfloat(d24: u32) -> f32 {
    const MAX_D24: f32 = 16_777_215.0; // (1 << 24) - 1
    ((d24 & 0x00FF_FFFF) as f32) / MAX_D24
}

/// Converts a `D32_SFLOAT` depth value to 24-bit `D24_UNORM` using round-to-nearest-even
/// for AMD/RADV `D24_UNORM_S8_UINT` emulation readback/upload (Item 4).
#[inline]
pub fn d32_sfloat_to_d24_unorm_rne(z: f32) -> u32 {
    const MAX_D24: f64 = 16_777_215.0;
    if !z.is_finite() {
        return 0;
    }
    let scaled = (z.clamp(0.0, 1.0) as f64) * MAX_D24;
    let rounded = scaled.round_ties_even();
    (rounded as u32).min(0x00FF_FFFF)
}

/// Quantizes `z + bias` to 24-bit UNORM precision for single-sampled depth-enabled pixel shaders
/// when emulating `D24_UNORM_S8_UINT` on `D32_SFLOAT_S8_UINT` (Item 4).
#[inline]
pub fn quantize_d24_frag_depth(z: f32, bias: f32) -> f32 {
    d24_unorm_to_d32_sfloat(d32_sfloat_to_d24_unorm_rne(z + bias))
}

/// AMD/RADV `D24_UNORM_S8_UINT` emulation helper backed by `D32_SFLOAT_S8_UINT` (Item 4).
///
/// AMD hardware does not natively support `VK_FORMAT_D24_UNORM_S8_UINT`. This helper resolves
/// the backing Vulkan format to `D32_SFLOAT_S8_UINT`, converts packed `D24S8` upload payloads
/// into separate `D32_SFLOAT` + `S8_UINT` planes, quantizes fragment depth in-place to 24-bit
/// UNORM precision, and packs `D32_SFLOAT` + `S8_UINT` readbacks back to `D24_UNORM_S8_UINT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D24S8EmulationHelper {
    /// Logical format requested by the guest/caller.
    pub requested_format: vk::Format,
    /// Actual Vulkan format used to allocate the backing image.
    pub backing_format: vk::Format,
    /// Whether emulation is active (`requested == D24_UNORM_S8_UINT && backing == D32_SFLOAT_S8_UINT`).
    pub emulated: bool,
}

impl D24S8EmulationHelper {
    /// Resolves the backing format for `requested` given whether the physical device natively
    /// supports `D24_UNORM_S8_UINT` depth/stencil attachments.
    pub fn resolve(requested: vk::Format, device_supports_d24s8: bool) -> Self {
        if requested == vk::Format::D24_UNORM_S8_UINT && !device_supports_d24s8 {
            Self {
                requested_format: requested,
                backing_format: vk::Format::D32_SFLOAT_S8_UINT,
                emulated: true,
            }
        } else {
            Self {
                requested_format: requested,
                backing_format: requested,
                emulated: false,
            }
        }
    }

    /// Unpacks packed `D24_UNORM_S8_UINT` words (`bits[0..24] = D24`, `bits[24..32] = S8`)
    /// into separate `(D32_SFLOAT, S8_UINT)` planes suitable for uploading to a
    /// `D32_SFLOAT_S8_UINT` backing image.
    pub fn unpack_d24s8_for_upload(d24s8: &[u32]) -> (Vec<f32>, Vec<u8>) {
        let mut depth = Vec::with_capacity(d24s8.len());
        let mut stencil = Vec::with_capacity(d24s8.len());
        for &word in d24s8 {
            depth.push(d24_unorm_to_d32_sfloat(word & 0x00FF_FFFF));
            stencil.push((word >> 24) as u8);
        }
        (depth, stencil)
    }

    /// Packs `(D32_SFLOAT, S8_UINT)` readback planes back into `D24_UNORM_S8_UINT` words
    /// using round-to-nearest-even quantization.
    pub fn pack_d32s8_for_readback(depth_d32: &[f32], stencil_s8: &[u8]) -> Vec<u32> {
        let len = depth_d32.len().min(stencil_s8.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let d24 = d32_sfloat_to_d24_unorm_rne(depth_d32[i]) & 0x00FF_FFFF;
            let s8 = u32::from(stencil_s8[i]) << 24;
            out.push(d24 | s8);
        }
        out
    }

    /// Quantizes a `D32_SFLOAT` depth buffer in-place to 24-bit UNORM precision with `bias`.
    pub fn quantize_depth_slice(depth_d32: &mut [f32], bias: f32) {
        for z in depth_d32.iter_mut() {
            *z = quantize_d24_frag_depth(*z, bias);
        }
    }
}

/// Returns `true` when dynamic rendering must fall back to `VkRenderPass` + `VkFramebuffer`
/// for a single-depth-plane resolve above array layer 0 on AMD Windows drivers (Item 5).
#[inline]
pub fn needs_depth_array_render_pass_fallback(
    is_amd_windows: bool,
    base_array_layer: u32,
    layer_count: u32,
) -> bool {
    is_amd_windows && base_array_layer > 0 && layer_count == 1
}

/// The same texels in the other encoding (UNORM / sRGB), for an image a
/// title renders in one and samples in the other.
pub fn srgb_twin_format(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R8G8B8A8_UNORM => Some(vk::Format::R8G8B8A8_SRGB),
        vk::Format::R8G8B8A8_SRGB => Some(vk::Format::R8G8B8A8_UNORM),
        vk::Format::B8G8R8A8_UNORM => Some(vk::Format::B8G8R8A8_SRGB),
        vk::Format::B8G8R8A8_SRGB => Some(vk::Format::B8G8R8A8_UNORM),
        _ => None,
    }
}

/// Alternate sampled view format for a `MUTABLE_FORMAT` image: sRGB/UNORM pairs plus
/// 32-bit `R32_SFLOAT`/`R32_UINT` <-> `E5B9G9R9_UFLOAT_PACK32` light buffers.
pub fn alias_twin_format(format: vk::Format) -> Option<vk::Format> {
    if let Some(srgb) = srgb_twin_format(format) {
        return Some(srgb);
    }
    match format {
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT => Some(vk::Format::E5B9G9R9_UFLOAT_PACK32),
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => Some(vk::Format::R32_UINT),
        _ => None,
    }
}

/// Whether two images of different aspects (depth vs color) have identical
/// texel bit layouts (`D16_UNORM <-> R16_UNORM`, `D32_SFLOAT <-> R32_SFLOAT/R32_UINT`).
pub fn formats_cross_aspect_compatible(a: vk::Format, b: vk::Format) -> Option<u64> {
    match (a, b) {
        (vk::Format::D16_UNORM, vk::Format::R16_UNORM | vk::Format::R16_UINT)
        | (vk::Format::R16_UNORM | vk::Format::R16_UINT, vk::Format::D16_UNORM) => Some(2),
        (
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::R32_SFLOAT | vk::Format::R32_UINT,
        )
        | (
            vk::Format::R32_SFLOAT | vk::Format::R32_UINT,
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT,
        ) => Some(4),
        _ => None,
    }
}

/// Whether `vkCmdCopyImage` may copy directly between `a` and `b` (same format
/// or same texel-size color compatibility class).
pub fn formats_copy_compatible(a: vk::Format, b: vk::Format) -> bool {
    if a == b {
        return true;
    }
    let is_16bit_color = |f: vk::Format| {
        matches!(
            f,
            vk::Format::R16_SFLOAT
                | vk::Format::R16_UNORM
                | vk::Format::R16_UINT
                | vk::Format::R16_SINT
                | vk::Format::R8G8_UNORM
                | vk::Format::R8G8_UINT
                | vk::Format::R8G8_SINT
                | vk::Format::A1R5G5B5_UNORM_PACK16
                | vk::Format::R5G6B5_UNORM_PACK16
        )
    };
    let is_32bit_color = |f: vk::Format| {
        matches!(
            f,
            vk::Format::R8G8B8A8_UNORM
                | vk::Format::R8G8B8A8_SRGB
                | vk::Format::B8G8R8A8_UNORM
                | vk::Format::B8G8R8A8_SRGB
                | vk::Format::R32_SFLOAT
                | vk::Format::R32_UINT
                | vk::Format::R32_SINT
                | vk::Format::E5B9G9R9_UFLOAT_PACK32
                | vk::Format::B10G11R11_UFLOAT_PACK32
                | vk::Format::A2B10G10R10_UNORM_PACK32
                | vk::Format::A2R10G10B10_UNORM_PACK32
                | vk::Format::R16G16_SFLOAT
                | vk::Format::R16G16_UNORM
                | vk::Format::R16G16_UINT
                | vk::Format::R16G16_SINT
        )
    };
    let is_64bit_color = |f: vk::Format| {
        matches!(
            f,
            vk::Format::R16G16B16A16_SFLOAT
                | vk::Format::R16G16B16A16_UNORM
                | vk::Format::R16G16B16A16_UINT
                | vk::Format::R16G16B16A16_SINT
                | vk::Format::R32G32_SFLOAT
                | vk::Format::R32G32_UINT
                | vk::Format::R32G32_SINT
        )
    };
    let is_128bit_color = |f: vk::Format| {
        matches!(
            f,
            vk::Format::R32G32B32A32_SFLOAT
                | vk::Format::R32G32B32A32_UINT
                | vk::Format::R32G32B32A32_SINT
        )
    };
    (is_16bit_color(a) && is_16bit_color(b))
        || (is_32bit_color(a) && is_32bit_color(b))
        || (is_64bit_color(a) && is_64bit_color(b))
        || (is_128bit_color(a) && is_128bit_color(b))
}

/// Returns the `(sampled/attachment, storage)` format pair for `VkImageFormatListCreateInfo`
/// mutable UAV emulation (`R9G9B9E5`, `B5G5R5A1`, sRGB, Item 6).
pub fn mutable_uav_format_list(format: vk::Format) -> Option<[vk::Format; 2]> {
    match format {
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => Some([format, vk::Format::R32_UINT]),
        vk::Format::A1R5G5B5_UNORM_PACK16 => Some([format, vk::Format::R16_UINT]),
        vk::Format::R8G8B8A8_SRGB => Some([format, vk::Format::R8G8B8A8_UNORM]),
        vk::Format::B8G8R8A8_SRGB => Some([format, vk::Format::B8G8R8A8_UNORM]),
        _ => None,
    }
}

/// Selects Vulkan format and swizzle for `A8_UNORM` (Item 6).
pub fn a8_unorm_format_and_swizzle(
    is_render_target: bool,
    has_maintenance5: bool,
) -> (vk::Format, vk::ComponentMapping) {
    if is_render_target && has_maintenance5 {
        (vk::Format::A8_UNORM_KHR, vk::ComponentMapping::default())
    } else {
        (
            vk::Format::R8_UNORM,
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::ZERO,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::R,
            },
        )
    }
}

/// Unaligned buffer clear plan: `vkCmdFillBuffer` for the 4-byte aligned middle,
/// scratch `vkCmdCopyBuffer` for unaligned head/tail ends (Item 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnalignedClearPlan {
    pub head: Option<(u64, u64)>,
    pub fill_middle: Option<(u64, u64)>,
    pub tail: Option<(u64, u64)>,
}

pub fn plan_unaligned_buffer_clear(offset: u64, size: u64) -> UnalignedClearPlan {
    if size == 0 {
        return UnalignedClearPlan {
            head: None,
            fill_middle: None,
            tail: None,
        };
    }
    let end = offset + size;
    let aligned_start = offset.next_multiple_of(4);
    let aligned_end = end & !3;
    if aligned_start >= aligned_end {
        return UnalignedClearPlan {
            head: Some((offset, size)),
            fill_middle: None,
            tail: None,
        };
    }
    UnalignedClearPlan {
        head: (aligned_start > offset).then_some((offset, aligned_start - offset)),
        fill_middle: Some((aligned_start, aligned_end - aligned_start)),
        tail: (end > aligned_end).then_some((aligned_end, end - aligned_end)),
    }
}

impl PackedDepthStencil {
    fn new(img: &GpuImage, bytes: usize, stencil_offset: usize) -> Self {
        let mut layout = Self {
            copies: Vec::new(),
            levels: Vec::new(),
            plane_bytes: 0,
            texel_bytes: element_bytes(img.format),
            stencil_offset,
        };
        let mut packed_offset = 0;
        for level in 0..img.mips {
            let (width, height) = level_extent(img.width, img.height, level);
            let texels = width as usize * height as usize * img.level_slices(level) as usize;
            let packed_size = texels * layout.texel_bytes;
            if packed_size > bytes - packed_offset {
                break;
            }
            let depth_offset = layout.plane_bytes.next_multiple_of(512);
            let stencil_plane = (depth_offset + texels * 4).next_multiple_of(512);
            layout.plane_bytes = (stencil_plane + texels).next_multiple_of(512);
            layout
                .levels
                .push((packed_offset, depth_offset, stencil_plane, texels));
            let depth = if matches!(img.shape, ImageShape::D3 { .. }) {
                img.level_slices(level)
            } else {
                1
            };
            for (aspect, offset) in [
                (vk::ImageAspectFlags::DEPTH, depth_offset),
                (vk::ImageAspectFlags::STENCIL, stencil_plane),
            ] {
                layout.copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(aspect)
                                .mip_level(level)
                                .layer_count(img.shape.layers()),
                        )
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth,
                        }),
                );
            }
            packed_offset += packed_size;
        }
        layout
    }

    fn unpack(&self, packed: &[u8], planes: &mut [u8]) {
        for &(guest, depth, stencil, texels) in &self.levels {
            for pixel in 0..texels {
                let guest = guest + pixel * self.texel_bytes;
                let depth = depth + pixel * 4;
                planes[depth..depth + self.stencil_offset]
                    .copy_from_slice(&packed[guest..guest + self.stencil_offset]);
                planes[stencil + pixel] = packed[guest + self.stencil_offset];
            }
        }
    }

    fn pack(&self, planes: &[u8], packed: &mut [u8]) {
        for &(guest, depth, stencil, texels) in &self.levels {
            for pixel in 0..texels {
                let guest = guest + pixel * self.texel_bytes;
                let depth = depth + pixel * 4;
                packed[guest..guest + self.stencil_offset]
                    .copy_from_slice(&planes[depth..depth + self.stencil_offset]);
                packed[guest + self.stencil_offset] = planes[stencil + pixel];
            }
        }
    }
}

/// Bytes per texel (or per 4×4 block for BCn) of the formats Strata makes.
pub fn element_bytes(format: vk::Format) -> usize {
    use vk::Format as F;
    match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::S8_UINT => 1,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_SFLOAT
        | F::R16_UINT
        | F::R16_SINT
        | F::D16_UNORM
        | F::B5G6R5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16 => 2,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R32G32_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK
        | F::D32_SFLOAT_S8_UINT => 8,
        F::R32G32B32_SFLOAT | F::R32G32B32_UINT | F::R32G32B32_SINT => 12,
        F::R32G32B32A32_SFLOAT
        | F::R32G32B32A32_UINT
        | F::R32G32B32A32_SINT
        | F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => 16,
        _ => 4,
    }
}

/// A full-image barrier (every level, layer and aspect of `img`) between
/// any earlier and any later work.
///
/// # Safety
/// `cmd` is recording.
pub(crate) unsafe fn barrier_image(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    img: &GpuImage,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    unsafe {
        barrier_range(
            dev,
            cmd,
            img.image,
            from,
            to,
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect_of(img.format))
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )
    }
}

/// GPU-only clear barrier before `cmd_clear_*_image` (omits `HOST` stage/access).
pub(crate) unsafe fn barrier_image_before_clear(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    img: &GpuImage,
    partial: bool,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(if partial {
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        } else {
            vk::AccessFlags2::MEMORY_WRITE
        })
        .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(if partial {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::UNDEFINED
        })
        .new_layout(vk::ImageLayout::GENERAL)
        .image(img.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect_of(img.format))
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )];
    unsafe {
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        );
    }
}

/// GPU-only clear barrier after `cmd_clear_*_image` (omits `HOST` stage/access).
pub(crate) unsafe fn barrier_image_after_clear(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    img: &GpuImage,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(img.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect_of(img.format))
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )];
    unsafe {
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        );
    }
}

/// GPU-only attachment barrier before `cmd_begin_rendering` (omits `HOST`
/// stage/access inside deferred batches, since `vkQueueSubmit` already
/// synchronizes prior host writes and `batch.rs` emits one host-read barrier
/// at batch end).
pub(crate) unsafe fn barrier_image_for_attachment(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    img: &GpuImage,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
        )
        .dst_access_mask(
            vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(img.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect_of(img.format))
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )];
    unsafe {
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        );
    }
}

/// GPU-only attachment barrier after `cmd_end_rendering` (omits `HOST`
/// stage/access inside deferred batches).
pub(crate) unsafe fn barrier_image_after_attachment(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    img: &GpuImage,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
        )
        .src_access_mask(
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(img.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect_of(img.format))
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )];
    unsafe {
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        );
    }
}

/// Lets the next work write a kept scratch buffer this work copied through.
unsafe fn scratch_barrier(dev: &ash::Device, cmd: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: forwarded from the caller.
    unsafe { dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

unsafe fn barrier_range(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
    range: vk::ImageSubresourceRange,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
        .dst_access_mask(
            vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE
                | vk::AccessFlags2::HOST_READ,
        )
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(range)];
    // SAFETY: forwarded from the caller.
    unsafe {
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&b),
        )
    };
}

/// How [`ComputeRunner::land_alias_gpu`] moves an image's texels between
/// title memory and tight levels.
#[derive(Clone, Copy)]
pub enum TileXfer<'a> {
    /// `detile.slang` jobs (Strata's surface model).
    Jobs(&'a [GpuDetileJob]),
    /// `table_retile.slang`: `count` elements of `dwords` dwords, their
    /// byte offsets a u32 table at GPU address `bda` (console layouts).
    Table { bda: u64, count: u32, dwords: u32 },
}

/// One owed image for [`ComputeRunner::land_alias_gpu`]: its levels are
/// retiled by `jobs` into title memory at GPU address `bda`.
pub struct AliasLanding<'a> {
    pub image: &'a GpuImage,
    pub xfer: TileXfer<'a>,
    pub tight: usize,
    pub block: u32,
    pub bda: u64,
    pub foot: usize,
}

/// One slice of a GPU detile ([`ComputeRunner::upload_image_detiled_gpu`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDetileJob {
    /// Byte offset of the tiled slice in the source.
    pub src_offset: u64,
    /// Byte offset of the packed slice in the tight output.
    pub dst_offset: u64,
    /// Elements (texels, or 4×4 blocks).
    pub width: u32,
    pub height: u32,
    /// Bytes per element (1, 2, 4, 8 or 16).
    pub bpp: u32,
    /// `detile.slang` swizzle mode (0 linear with tight pitch, 1 8×8 Morton).
    pub mode: u32,
}

/// Reject malformed jobs before GPU buffer-device-address accesses. The output
/// must be entirely covered exactly once, so the image copy cannot read
/// uninitialized bytes and concurrent invocations cannot race on output.
fn validate_detile_jobs(
    jobs: &[GpuDetileJob],
    src_len: usize,
    tight_len: usize,
) -> Result<(), GpuError> {
    let invalid = || GpuError::Unsupported("invalid GPU detile job or buffer range");
    let mut outputs = Vec::with_capacity(jobs.len());
    for job in jobs {
        if job.width == 0
            || job.height == 0
            || job.width > u32::MAX - 7
            || !matches!(job.bpp, 1 | 2 | 4 | 8 | 16)
            || !matches!(job.mode, 0 | 1 | 2 | 25 | 26 | 27)
        {
            return Err(invalid());
        }
        let (w, h, bpp) = (
            u64::from(job.width),
            u64::from(job.height),
            u64::from(job.bpp),
        );
        let linear = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(bpp))
            .ok_or_else(invalid)?;
        let tiled = match job.mode {
            0 => Some(linear),
            2 => w
                .checked_mul(bpp)
                .and_then(|n| n.checked_add(255))
                .map(|n| n & !255)
                .and_then(|pitch| pitch.checked_mul(h)),
            _ => w
                .div_ceil(8)
                .checked_mul(h.div_ceil(8))
                .and_then(|n| n.checked_mul(64))
                .and_then(|n| n.checked_mul(bpp)),
        }
        .ok_or_else(invalid)?;
        let src_end = job.src_offset.checked_add(tiled).ok_or_else(invalid)?;
        let dst_end = job.dst_offset.checked_add(linear).ok_or_else(invalid)?;
        if src_end > src_len as u64
            || dst_end > tight_len as u64
            || job.src_offset % bpp != 0
            || job.dst_offset % bpp != 0
        {
            return Err(invalid());
        }
        outputs.push((job.dst_offset, dst_end));
    }
    outputs.sort_unstable();
    let mut cursor = 0;
    for (start, end) in outputs {
        if start != cursor {
            return Err(invalid());
        }
        cursor = end;
    }
    if cursor != tight_len as u64 || cursor == 0 {
        return Err(invalid());
    }
    Ok(())
}

fn validate_mirror_patch(
    jobs: &[GpuDetileJob],
    mirror_size: u64,
    tight_len: usize,
    entries: &[(u32, u32)],
) -> Result<(), GpuError> {
    let invalid = || GpuError::Unsupported("invalid GPU mirror patch or buffer range");
    let size = usize::try_from(mirror_size).map_err(|_| invalid())?;
    validate_detile_jobs(jobs, size, tight_len)?;
    u32::try_from(entries.len()).map_err(|_| invalid())?;
    let mut offsets = std::collections::HashSet::with_capacity(entries.len());
    for &(offset, _) in entries {
        // Scatter invocations run concurrently; duplicate destinations would race.
        if u64::from(offset) * 4 + 4 > mirror_size || !offsets.insert(offset) {
            return Err(invalid());
        }
    }
    entries.len().checked_mul(8).ok_or_else(invalid)?;
    Ok(())
}

fn validate_detile_dispatch_limits(
    jobs: &[GpuDetileJob],
    limits: [u32; 3],
) -> Result<(), GpuError> {
    if limits[2] == 0
        || jobs
            .iter()
            .any(|job| job.width.div_ceil(8) > limits[0] || job.height.div_ceil(8) > limits[1])
    {
        return Err(GpuError::Unsupported("GPU detile exceeds dispatch limits"));
    }
    Ok(())
}

/// The dedicated transfer (copy engine) queue of a [`ComputeRunner`].
pub struct TransferQueue {
    pub(crate) family: u32,
    /// Whether the family takes `vkQueueBindSparse`.
    pub(crate) binds_sparse: bool,
    pub(crate) queue: std::sync::Mutex<vk::Queue>,
    pub(crate) pool: std::sync::Mutex<vk::CommandPool>,
}

/// An image upload running on the transfer queue
/// ([`ComputeRunner::upload_image_levels_async`]). The image must not be
/// used until [`ComputeRunner::finish_upload`] hands it to the main queue.
pub struct PendingUpload {
    ticket: u64,
    fence: vk::Fence,
    cmd: vk::CommandBuffer,
    staging: Staging,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    engine: UploadEngine,
    pub(crate) started: std::time::Instant,
    pub(crate) bytes: u64,
}

/// Which engine runs a [`PendingUpload`].
enum UploadEngine {
    /// A copy on the dedicated transfer queue, released to the main queue
    /// family and signalling `released` for the acquire.
    Transfer { released: vk::Semaphore },
    /// A GPU detile + copy on the main queue (`tight`: its VRAM scratch).
    Compute { tight: crate::runner::BdaBuffer },
}

// SAFETY: Vulkan handles and a staging buffer only touched by the runner.
unsafe impl Send for PendingUpload {}

impl ComputeRunner {
    /// Whether the device has a dedicated transfer queue for
    /// [`Self::upload_image_levels_async`].
    pub fn has_transfer_queue(&self) -> bool {
        self.transfer.is_some()
    }

    /// Starts uploading `tight` (as [`Self::upload_image_levels`] lays it out)
    /// into a newly created, unused `img` on the dedicated transfer queue and returns without
    /// waiting. `Ok(None)`: no transfer queue (upload synchronously instead).
    /// The copy ends with a queue-family release to the main queue.
    pub fn upload_image_levels_async(
        &self,
        img: &GpuImage,
        tight: &[u8],
        block: u32,
    ) -> Result<Option<PendingUpload>, GpuError> {
        let _gpu_label = crate::gpu_times::label_named("upload_image_levels_async");
        let Some(t) = &self.transfer else {
            return Ok(None);
        };
        if block == 0 || tight.len() != img.tight_bytes(element_bytes(img.format), block) {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED.into());
        }
        let regions = copy_regions(img, tight.len(), block);
        let staging = self.image_staging(tight)?;
        let regions = staging.place(&regions);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect_of(img.format))
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        // SAFETY: a command buffer from the transfer pool, submitted to the
        // transfer queue (both externally synchronised by their mutexes).
        unsafe {
            let pool = t.pool.lock().unwrap_or_else(|e| e.into_inner());
            let cmd = match self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(*pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) {
                Ok(c) => c[0],
                Err(e) => {
                    self.retire_staging(staging);
                    return Err(e.into());
                }
            };
            let record = || -> Result<(), vk::Result> {
                self.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img.image)
                    .subresource_range(range)];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
                self.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer(),
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
                // Release to the main queue family (acquired in finish_upload).
                let release = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(t.family)
                    .dst_queue_family_index(self.queue_family)
                    .image(img.image)
                    .subresource_range(range)];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&release),
                );
                self.device.end_command_buffer(cmd)
            };
            let sync = record().and_then(|()| {
                let fence = self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)?;
                match self
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                {
                    Ok(released) => Ok((fence, released)),
                    Err(error) => {
                        self.device.destroy_fence(fence, None);
                        Err(error)
                    }
                }
            });
            let (fence, released) = match sync {
                Ok(f) => f,
                Err(e) => {
                    self.device.free_command_buffers(*pool, &[cmd]);
                    self.retire_staging(staging);
                    return Err(e.into());
                }
            };
            let cmds = [cmd];
            let signals = [released];
            let submit = [vk::SubmitInfo::default()
                .command_buffers(&cmds)
                .signal_semaphores(&signals)];
            let queue = t.queue.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = self.device.queue_submit(*queue, &submit, fence) {
                self.device.destroy_semaphore(released, None);
                self.device.destroy_fence(fence, None);
                self.device.free_command_buffers(*pool, &[cmd]);
                self.retire_staging(staging);
                return Err(e.into());
            }
            crate::perf::upload_bytes(tight.len() as u64);
            let bytes = staging.size();
            Ok(Some(PendingUpload {
                ticket: self
                    .upload_retirement
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .submitted(),
                fence,
                cmd,
                staging,
                image: img.image,
                range,
                engine: UploadEngine::Transfer { released },
                started: std::time::Instant::now(),
                bytes,
            }))
        }
    }

    /// Whether the transfer fence signaled. The image becomes usable after
    /// `finish_upload` acquires it on the graphics queue.
    pub fn upload_ready(&self, p: &PendingUpload) -> Result<bool, GpuError> {
        // SAFETY: a fence this runner created.
        Ok(unsafe { self.device.get_fence_status(p.fence) }?)
    }

    /// Completes an upload: waits for the copy if it is still running,
    /// acquires the image on the main queue (layout `GENERAL`) and frees the
    /// staging memory.
    pub fn finish_upload(&self, p: PendingUpload) -> Result<(), GpuError> {
        let _gpu_label = crate::gpu_times::label_named("finish_upload");
        let ticket = p.ticket;
        let result = self.finish_upload_inner(p);
        // Both success and error paths drain or lose the device before
        // destroying the ticket resources. Successful publication remains per image.
        self.upload_retirement
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish(ticket);
        result
    }

    /// Last contiguous upload ticket whose resources have been retired.
    pub fn retired_upload_prefix(&self) -> u64 {
        self.upload_retirement
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retired()
    }

    fn finish_upload_inner(&self, p: PendingUpload) -> Result<(), GpuError> {
        let released = match p.engine {
            UploadEngine::Compute { tight } => {
                // SAFETY: the fence and command buffer belong to the main
                // queue and pool; released once the GPU is done with them.
                let waited = {
                    // The fallback may call vkQueueWaitIdle, which requires
                    // external synchronization with all use of this queue.
                    let _queue = self.lock_queue();
                    unsafe { self.wait_submitted_fence(self.queue, p.fence) }
                };
                unsafe {
                    self.device.destroy_fence(p.fence, None);
                    let _pool = self.cmd_pool_lock.lock().unwrap_or_else(|e| e.into_inner());
                    self.device.free_command_buffers(self.cmd_pool, &[p.cmd]);
                }
                self.retire_staging(p.staging);
                self.free_bda_buffer(tight);
                return waited.map_err(GpuError::from);
            }
            UploadEngine::Transfer { released } => released,
        };
        let t = self
            .transfer
            .as_ref()
            .expect("upload belongs to a transfer queue");
        // SAFETY: the fence and command buffer belong to the transfer queue;
        // the acquire runs on the main queue after the copy completed.
        let waited = {
            let queue = t.queue.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { self.wait_submitted_fence(*queue, p.fence) }
        };
        let acquire = waited.map_err(GpuError::from).and_then(|()| {
            self.one_shot_waiting_on(Some(released), |dev, cmd| unsafe {
                let b = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(t.family)
                    .dst_queue_family_index(self.queue_family)
                    .image(p.image)
                    .subresource_range(p.range)];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&b),
                );
            })
        });
        unsafe {
            self.device.destroy_semaphore(released, None);
            self.device.destroy_fence(p.fence, None);
            let pool = t.pool.lock().unwrap_or_else(|e| e.into_inner());
            self.device.free_command_buffers(*pool, &[p.cmd]);
        }
        self.retire_staging(p.staging);
        acquire
    }

    /// The default (1-texel) image standing in for a texture of `shape`
    /// until its upload finishes.
    pub fn placeholder_image(&self, shape: ImageShape) -> Option<&GpuImage> {
        match shape {
            ImageShape::D3 { .. } => self.default_3d.as_ref(),
            ImageShape::Cube { .. } => self.default_cube.as_ref(),
            _ => self.default_image.as_ref(),
        }
    }
}

#[cfg(test)]
mod detile_upload_tests {
    use super::*;

    fn linear_job(w: u32, h: u32) -> GpuDetileJob {
        GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: w,
            height: h,
            bpp: 4,
            mode: 0,
        }
    }

    #[test]
    fn async_gpu_detile_and_mirror_patch_round_trip() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (w, h) = (64u32, 32u32);
        let len = (w * h * 4) as usize;
        let mut src: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
        let img = runner
            .create_image_2d(vk::Format::R8G8B8A8_UNORM, w, h, false, Default::default())
            .unwrap();
        let jobs = [linear_job(w, h)];
        let p = runner
            .upload_image_detiled_gpu_async(&img, &src, &jobs, len, 1)
            .unwrap();
        runner.finish_upload(p).unwrap();
        assert_eq!(runner.read_image(&img, len).unwrap(), src);

        // Patch two dwords through the VRAM mirror.
        let mirror = runner.alloc_vram_bda_buffer(len as u64, &src).unwrap();
        src[400..404].copy_from_slice(&0xA1B2_C3D4u32.to_le_bytes());
        src[len - 4..].copy_from_slice(&7u32.to_le_bytes());
        let writes = [(100, 0xA1B2_C3D4), ((len / 4 - 1) as u32, 7)];
        runner
            .patch_mirror_and_detile(&img, &mirror, &writes, &jobs, len, 1)
            .unwrap();
        assert_eq!(runner.read_image(&img, len).unwrap(), src);
        runner.free_bda_buffer(mirror);
        runner.destroy_image(img);
    }
}

#[cfg(test)]
mod queue_conformance {
    use super::*;

    #[test]
    fn transfer_uploads_match_graphics_reference_when_acquired_in_reverse_order() {
        let Ok(runner) = ComputeRunner::new() else {
            eprintln!("SKIPPED transfer ownership: no Vulkan device");
            return;
        };
        let make = || {
            runner
                .create_image_2d(
                    vk::Format::R8G8B8A8_UNORM,
                    8,
                    4,
                    false,
                    vk::ComponentMapping::default(),
                )
                .unwrap()
        };
        let expected: Vec<_> = (0..128).map(|i| (i * 37) as u8).collect();
        let alternate: Vec<_> = expected.iter().map(|byte| !byte).collect();

        let reference = make();
        runner.upload_image(&reference, &expected).unwrap();

        let first = make();
        let second = make();
        if let Some(pending_a) = runner
            .upload_image_levels_async(&first, &expected, 1)
            .unwrap()
        {
            let pending_b = runner
                .upload_image_levels_async(&second, &alternate, 1)
                .unwrap()
                .unwrap();
            let before = runner.retired_upload_prefix();
            runner.finish_upload(pending_b).unwrap();
            assert_eq!(runner.retired_upload_prefix(), before);
            runner.finish_upload(pending_a).unwrap();
            assert_eq!(runner.retired_upload_prefix(), before + 2);
        } else {
            eprintln!("Dedicated transfer queue unavailable; checking graphics-queue fallback");
            runner.upload_image(&first, &expected).unwrap();
            runner.upload_image(&second, &alternate).unwrap();
        }
        assert_eq!(
            runner.read_image(&first, 128).unwrap(),
            runner.read_image(&reference, 128).unwrap()
        );
        assert_eq!(runner.read_image(&second, 128).unwrap(), alternate);
        runner.upload_image(&first, &alternate).unwrap();
        assert_eq!(runner.read_image(&first, 128).unwrap(), alternate);
        for image in [reference, first, second] {
            runner.destroy_image(image);
        }
    }

    #[test]
    fn d24s8_emulation_rne_and_amd_depth_layer_fallback() {
        assert_eq!(d32_sfloat_to_d24_unorm_rne(0.0), 0);
        assert_eq!(d32_sfloat_to_d24_unorm_rne(1.0), 0x00FF_FFFF);
        assert_eq!(d32_sfloat_to_d24_unorm_rne(f32::NAN), 0);
        let mid = 0x0080_0000u32;
        assert_eq!(
            d32_sfloat_to_d24_unorm_rne(d24_unorm_to_d32_sfloat(mid)),
            mid
        );
        let q = quantize_d24_frag_depth(0.5, 1.0 / 16_777_215.0);
        assert!(q > 0.5 && q < 0.5001);

        assert!(needs_depth_array_render_pass_fallback(true, 1, 1));
        assert!(!needs_depth_array_render_pass_fallback(true, 0, 1));
        assert!(!needs_depth_array_render_pass_fallback(true, 2, 4));
        assert!(!needs_depth_array_render_pass_fallback(false, 1, 1));

        let emu = D24S8EmulationHelper::resolve(vk::Format::D24_UNORM_S8_UINT, false);
        assert!(emu.emulated);
        assert_eq!(emu.backing_format, vk::Format::D32_SFLOAT_S8_UINT);
        let native = D24S8EmulationHelper::resolve(vk::Format::D24_UNORM_S8_UINT, true);
        assert!(!native.emulated);
        assert_eq!(native.backing_format, vk::Format::D24_UNORM_S8_UINT);

        let src = [0xAA00_0000u32, 0x5580_0000u32, 0xFFFF_FFFFu32];
        let (mut d32, s8) = D24S8EmulationHelper::unpack_d24s8_for_upload(&src);
        assert_eq!(s8, vec![0xAA, 0x55, 0xFF]);
        D24S8EmulationHelper::quantize_depth_slice(&mut d32, 0.0);
        let roundtrip = D24S8EmulationHelper::pack_d32s8_for_readback(&d32, &s8);
        assert_eq!(roundtrip, src);
    }
}

#[cfg(test)]
mod detile_job_validation_tests {
    use super::*;

    #[test]
    fn mirror_patch_rejects_out_of_bounds_and_racing_writes() {
        let job = GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: 4,
            height: 4,
            bpp: 4,
            mode: 0,
        };
        assert!(validate_mirror_patch(&[job], 64, 64, &[(0, 1), (15, 2)]).is_ok());
        assert!(validate_mirror_patch(&[job], 64, 64, &[(16, 1)]).is_err());
        assert!(validate_mirror_patch(&[job], 64, 64, &[(1, 1), (1, 2)]).is_err());
        assert!(validate_mirror_patch(&[job], 63, 64, &[]).is_err());
    }

    #[test]
    fn rejects_dispatches_exceeding_device_limits() {
        let job = GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: 9,
            height: 17,
            bpp: 4,
            mode: 0,
        };
        assert!(validate_detile_dispatch_limits(&[job], [2, 3, 1]).is_ok());
        assert!(validate_detile_dispatch_limits(&[job], [1, 3, 1]).is_err());
        assert!(validate_detile_dispatch_limits(&[job], [2, 2, 1]).is_err());
        assert!(validate_detile_dispatch_limits(&[job], [2, 3, 0]).is_err());
    }

    #[test]
    fn rejects_short_buffers_overlaps_gaps_and_unsupported_modes() {
        let job = GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: 9,
            height: 9,
            bpp: 4,
            mode: 1,
        };
        assert!(validate_detile_jobs(&[job], 1024, 324).is_ok());
        assert!(validate_detile_jobs(&[job], 1023, 324).is_err());
        assert!(validate_detile_jobs(&[job], 1024, 323).is_err());
        assert!(validate_detile_jobs(&[job, job], 1024, 648).is_err());
        assert!(
            validate_detile_jobs(
                &[GpuDetileJob {
                    dst_offset: 4,
                    ..job
                }],
                1024,
                328
            )
            .is_err()
        );
        assert!(validate_detile_jobs(&[GpuDetileJob { mode: 0x101, ..job }], 1024, 324).is_err());
        assert!(
            validate_detile_jobs(
                &[GpuDetileJob {
                    src_offset: u64::MAX,
                    ..job
                }],
                1024,
                324
            )
            .is_err()
        );
    }

    #[test]
    fn validates_pitched_rows_and_partial_tiles() {
        let job = GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: 3,
            height: 2,
            bpp: 4,
            mode: 2,
        };
        assert!(validate_detile_jobs(&[job], 512, 24).is_ok());
        assert!(validate_detile_jobs(&[job], 511, 24).is_err());
    }

    #[test]
    fn in_image_bounds_validates_mips_layers_and_3d_slices() {
        assert!(in_image_bounds(
            4,
            6,
            1,
            vk::ImageViewType::CUBE,
            0,
            4,
            0,
            6
        ));
        // OOB mip range rejected.
        assert!(!in_image_bounds(
            4,
            1,
            1,
            vk::ImageViewType::TYPE_2D,
            2,
            3,
            0,
            1
        ));
        // OOB array layer range rejected.
        assert!(!in_image_bounds(
            1,
            4,
            1,
            vk::ImageViewType::TYPE_2D_ARRAY,
            0,
            1,
            2,
            3
        ));
        // 3D slice bounds at mip 1 (depth 8 >> 1 = 4 slices).
        assert!(in_image_bounds_3d(
            4,
            1,
            8,
            vk::ImageViewType::TYPE_3D,
            1,
            1,
            0,
            1,
            0,
            4
        ));
        assert!(!in_image_bounds_3d(
            4,
            1,
            8,
            vk::ImageViewType::TYPE_3D,
            1,
            1,
            0,
            1,
            2,
            3
        ));
        let ok_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(1)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);
        assert!(
            validate_image_view_bounds(4, 1, 8, vk::ImageViewType::TYPE_3D, ok_range, 0, 4).is_ok()
        );
        // OOB 3D slice range must return Err (never Ok(VK_NULL_HANDLE)).
        assert_eq!(
            validate_image_view_bounds(4, 1, 8, vk::ImageViewType::TYPE_3D, ok_range, 2, 3),
            Err(vk::Result::ERROR_VALIDATION_FAILED_EXT)
        );
    }

    #[test]
    fn cube_on_storage_array_and_2d_on_3d_views() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let cube_arr = runner
            .create_image(&ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 16,
                height: 16,
                shape: ImageShape::D2 { layers: 6 },
                mips: 1,
                storage: true,
                components: vk::ComponentMapping::default(),
            })
            .expect("storage 6-layer 2D array");
        assert!(cube_arr.view_for(ImageDim::Cube).is_some());
        assert!(cube_arr.view_for(ImageDim::D2Array).is_some());
        assert!(cube_arr.view_for(ImageDim::D2).is_some());
        runner.destroy_image(cube_arr);

        let vol = runner
            .create_image(&ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 16,
                height: 16,
                shape: ImageShape::D3 { depth: 17 },
                mips: 2,
                storage: false,
                components: vk::ComponentMapping::default(),
            })
            .expect("3D volume with 2D/2DArray views");
        // One slice of the volume is not its level: an error, not zeros.
        let slice = (vol.width * vol.height) as usize * element_bytes(vol.format);
        assert!(runner.read_image(&vol, slice).is_err());
        assert!(runner.read_image(&vol, slice * 17).is_ok());
        assert!(vol.view_for(ImageDim::D3).is_some());
        assert!(vol.view_for(ImageDim::D2).is_some());
        assert!(vol.view_for(ImageDim::D2Array).is_some());
        runner.destroy_image(vol);
    }
}

#[cfg(test)]
mod copy_tests {
    use super::*;

    fn test_runner(what: &str) -> Option<ComputeRunner> {
        match ComputeRunner::new() {
            Ok(r) => Some(r),
            Err(e) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping {what}: {e}");
                None
            }
            Err(e) => panic!("{e}"),
        }
    }

    /// A BC7 image stored to gets block views (one 16-byte element a block) beside its BC7 sampled
    /// views.
    #[test]
    fn block_compressed_storage_images_have_block_views() {
        let Some(runner) = test_runner("block views") else {
            return;
        };
        let img = runner
            .create_image(&ImageSpec {
                format: vk::Format::BC7_UNORM_BLOCK,
                width: 32,
                height: 32,
                shape: ImageShape::D2 { layers: 2 },
                mips: 3,
                storage: true,
                components: Default::default(),
            })
            .unwrap();
        assert!(img.block_view_for(ImageDim::D2).is_some());
        assert!(img.block_view_for(ImageDim::D2Array).is_some());
        assert!(img.view_for(ImageDim::D2Array).is_some());
        runner.destroy_image(img);
    }

    /// A copy out of an owed image's title form (Morton-tiled here) gets
    /// the tiled bytes of the range asked for.
    #[test]
    fn copy_owed_range_copies_the_tiled_bytes() {
        let Some(runner) = test_runner("owed copy") else {
            return;
        };
        let img = runner
            .create_image(&ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 8,
                height: 8,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: Default::default(),
            })
            .unwrap();
        let drawn: Vec<u8> = (0..256).map(|i| (i * 7 + 1) as u8).collect();
        runner.upload_image_levels(&img, &drawn, 1).unwrap();
        let mut out = runner.alloc_bda_buffer(256).unwrap();
        // SAFETY: 256 bytes.
        unsafe { out.as_mut_slice::<u8>(256).fill(0) };
        let job = GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: 8,
            height: 8,
            bpp: 4,
            mode: 1,
        };
        runner
            .copy_owed_range(
                &img,
                TileXfer::Jobs(&[job]),
                256,
                1,
                256,
                64,
                128,
                out.buffer,
                16,
            )
            .unwrap();
        let mut tiled = vec![0u8; 256];
        for y in 0..8u32 {
            for x in 0..8u32 {
                let at = crate::gpu_decode::shader_tiled_offset(x, y, 8, 4, 1) as usize;
                let lin = ((y * 8 + x) * 4) as usize;
                tiled[at..at + 4].copy_from_slice(&drawn[lin..lin + 4]);
            }
        }
        // SAFETY: the copy finished (it waited outside a batch).
        let got = unsafe { out.as_slice::<u8>(256).to_vec() };
        assert_eq!(&got[16..144], &tiled[64..192]);
        assert!(got[..16].iter().all(|&b| b == 0));
        runner.free_bda_buffer(out);
        runner.destroy_image(img);
    }

    /// An owed image lands in (Morton-tiled) title memory on the GPU and
    /// the container over that memory is detiled from it.
    #[test]
    fn land_alias_gpu_retiles_and_refreshes_the_container() {
        let Some(runner) = test_runner("GPU landing") else {
            return;
        };
        let spec = ImageSpec {
            format: vk::Format::R8G8B8A8_UNORM,
            width: 8,
            height: 8,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: false,
            components: Default::default(),
        };
        let owed = runner.create_image(&spec).unwrap();
        let cont = runner.create_image(&spec).unwrap();
        let drawn: Vec<u8> = (0..256).map(|i| (i * 13 + 5) as u8).collect();
        runner.upload_image_levels(&owed, &drawn, 1).unwrap();
        runner.upload_image_levels(&cont, &[0u8; 256], 1).unwrap();
        let mut title = runner.alloc_bda_buffer(256).unwrap();
        // SAFETY: 256 bytes.
        unsafe { title.as_mut_slice::<u8>(256).fill(0xee) };
        let job = GpuDetileJob {
            src_offset: 0,
            dst_offset: 0,
            width: 8,
            height: 8,
            bpp: 4,
            mode: 1,
        };
        runner
            .land_alias_gpu(
                &[AliasLanding {
                    image: &owed,
                    xfer: TileXfer::Jobs(&[job]),
                    tight: 256,
                    block: 1,
                    bda: title.bda,
                    foot: 256,
                }],
                Some(AliasLanding {
                    image: &cont,
                    xfer: TileXfer::Jobs(&[job]),
                    tight: 256,
                    block: 1,
                    bda: title.bda,
                    foot: 256,
                }),
            )
            .unwrap();
        let back = runner.read_image_levels(&cont, 256, 1).unwrap();
        assert_eq!(back, drawn);
        // SAFETY: the landing finished (it waited outside a batch).
        let tiled = unsafe { title.as_slice::<u8>(256).to_vec() };
        for y in 0..8u32 {
            for x in 0..8u32 {
                let at = crate::gpu_decode::shader_tiled_offset(x, y, 8, 4, 1) as usize;
                let lin = ((y * 8 + x) * 4) as usize;
                assert_eq!(&tiled[at..at + 4], &drawn[lin..lin + 4], "texel {x},{y}");
            }
        }
        runner.free_bda_buffer(title);
        runner.destroy_image(owed);
        runner.destroy_image(cont);
    }

    /// A drawn 1-mip image copied into level 1 of a chain lands there
    /// whole, level 0 untouched (copies run in GENERAL).
    #[test]
    fn copy_image_subresource_lands_one_level_of_a_chain() {
        let runner = match ComputeRunner::new() {
            Ok(r) => r,
            Err(e) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping image copy: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let spec = |w, h, mips| ImageSpec {
            format: vk::Format::R8G8B8A8_UNORM,
            width: w,
            height: h,
            shape: ImageShape::D2 { layers: 1 },
            mips,
            storage: false,
            components: Default::default(),
        };
        let src = runner.create_image(&spec(8, 4, 1)).unwrap();
        let chain = runner.create_image(&spec(16, 8, 2)).unwrap();
        let drawn: Vec<u8> = (0..8 * 4 * 4).map(|i| (i * 7 + 3) as u8).collect();
        let level0 = vec![0x5a_u8; 16 * 8 * 4];
        let mut both = level0.clone();
        both.extend(vec![0_u8; 8 * 4 * 4]);
        runner.upload_image_levels(&src, &drawn, 1).unwrap();
        runner.upload_image_levels(&chain, &both, 1).unwrap();
        runner
            .copy_image_subresource(&src, 0, 0, &chain, 1, 0, 1)
            .unwrap();
        let back = runner.read_image_levels(&chain, both.len(), 1).unwrap();
        assert_eq!(&back[..level0.len()], &level0[..]);
        assert_eq!(&back[level0.len()..], &drawn[..]);
        runner.destroy_image(src);
        runner.destroy_image(chain);
    }

    #[test]
    fn copy_stencil_to_r32_widens_stencil_bytes() {
        let runner = match ComputeRunner::new() {
            Ok(r) => r,
            Err(e) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping stencil copy: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let ds = runner
            .create_image(&ImageSpec {
                format: vk::Format::D32_SFLOAT_S8_UINT,
                width: 8,
                height: 4,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: Default::default(),
            })
            .unwrap();
        let dst = runner
            .create_image(&ImageSpec {
                format: vk::Format::R32_SFLOAT,
                width: 8,
                height: 4,
                shape: ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: false,
                components: Default::default(),
            })
            .unwrap();
        let mut raw = Vec::with_capacity(8 * 4 * 8);
        for i in 0..32u8 {
            raw.extend_from_slice(&0.5f32.to_le_bytes());
            raw.extend_from_slice(&[i.wrapping_mul(3).wrapping_add(7), 0, 0, 0]);
        }
        runner.upload_image_levels(&ds, &raw, 1).unwrap();
        runner.copy_stencil_to_r32(&ds, &dst).unwrap();
        let back = runner.read_image(&dst, 32 * 4).unwrap();
        let got: Vec<u32> = back
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want: Vec<u32> = (0..32u32).map(|i| (i * 3 + 7) & 0xFF).collect();
        runner.destroy_image(ds);
        runner.destroy_image(dst);
        assert_eq!(got, want);
    }

    /// Copies between a colour plane and a depth one, one after another
    /// through the same kept buffer, each arrive whole. `--nocapture` shows
    /// what one costs, and a clear.
    #[test]
    fn planes_copied_one_after_another_stay_apart() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let (w, h) = (1280u32, 720u32);
        let make = |format| {
            runner
                .create_image_2d(format, w, h, false, Default::default())
                .unwrap()
        };
        let bytes = |k: u32| -> Vec<u8> {
            (0..w * h)
                .flat_map(|i| (((i * 7 + k * 991) % 4096) as f32 / 4096.0).to_le_bytes())
                .collect()
        };
        let sets: Vec<_> = (0..3u32)
            .map(|k| {
                let from = make(vk::Format::R32_SFLOAT);
                runner.upload_image_levels(&from, &bytes(k), 1).unwrap();
                let depth = make(vk::Format::D32_SFLOAT_S8_UINT);
                (from, depth, make(vk::Format::R32_SFLOAT))
            })
            .collect();
        for turn in 0..3 {
            runner.open_persistent_batch();
            let at = std::time::Instant::now();
            for _ in 0..16 {
                for (from, depth, back) in &sets {
                    runner
                        .deferrable(|| runner.copy_image_cross_aspect(from, depth, 1))
                        .unwrap();
                    runner
                        .deferrable(|| runner.copy_image_cross_aspect(depth, back, 1))
                        .unwrap();
                }
            }
            runner.flush_batch().unwrap();
            let copy = at.elapsed().as_secs_f64() * 1e3 / 96.0;
            runner.open_persistent_batch();
            let at = std::time::Instant::now();
            for _ in 0..96 {
                runner
                    .deferrable(|| {
                        runner.clear_image_aspects(&sets[turn].1, true, false, [0; 4], 0.0, 0)
                    })
                    .unwrap();
            }
            runner.flush_batch().unwrap();
            let part = at.elapsed().as_secs_f64() * 1e3 / 96.0;
            runner.open_persistent_batch();
            let at = std::time::Instant::now();
            for _ in 0..96 {
                runner
                    .deferrable(|| runner.clear_image(&sets[turn].1, [0; 4], 0.0, 0))
                    .unwrap();
            }
            runner.flush_batch().unwrap();
            let whole = at.elapsed().as_secs_f64() * 1e3 / 96.0;
            println!(
                "a copy {copy:.3} ms, a clear of the depth {part:.3} ms, of both {whole:.3} ms"
            );
        }
        for (k, (from, depth, back)) in (0u32..).zip(sets) {
            let got = runner.read_image(&back, (w * h * 4) as usize).unwrap();
            assert!(got == bytes(k), "set {k}");
            for image in [from, depth, back] {
                runner.destroy_image(image);
            }
        }
    }

    /// Integers are held in float images as their bits: a clear keeps them,
    /// those of no float (a denormal, a NaN) too.
    #[test]
    fn a_clear_keeps_the_bits_of_integers() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let image = runner
            .create_image_2d(vk::Format::R32_SFLOAT, 16, 16, false, Default::default())
            .unwrap();
        for bits in [0, 1, 0x2000_0081, 0x7f80_0001, u32::MAX] {
            runner.clear_image(&image, [bits; 4], 0.0, 0).unwrap();
            let back = runner.read_image(&image, 16 * 16 * 4).unwrap();
            assert!(
                back.chunks_exact(4).all(|c| c == bits.to_le_bytes()),
                "{bits:08x} {:x?}",
                &back[..4]
            );
        }
        runner.destroy_image(image);
    }

    #[test]
    fn copy_unorm16_to_depth32_gives_the_titles_float_for_every_step() {
        let runner = match ComputeRunner::new() {
            Ok(r) => r,
            Err(e) if !crate::context::require_gpu_from_env() => {
                eprintln!("skipping depth copy: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let make = |format| {
            runner
                .create_image(&ImageSpec {
                    format,
                    width: 256,
                    height: 256,
                    shape: ImageShape::D2 { layers: 1 },
                    mips: 1,
                    storage: false,
                    components: Default::default(),
                })
                .unwrap()
        };
        let steps = make(vk::Format::R16_UNORM);
        let plane = make(vk::Format::D32_SFLOAT_S8_UINT);
        let stencil = make(vk::Format::R32_SFLOAT);
        let raw: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        runner.upload_image_levels(&steps, &raw, 1).unwrap();
        runner
            .clear_image_aspects(&plane, true, true, [0; 4], 0.5, 9)
            .unwrap();
        runner.copy_unorm16_to_depth32(&steps, &plane).unwrap();
        let back = runner.read_image(&plane, 256 * 256 * 8).unwrap();
        // Depth and stencil words alternate.
        let depth: Vec<u32> = back
            .chunks_exact(8)
            .map(|c| u32::from_le_bytes(c[..4].try_into().unwrap()))
            .collect();
        runner.copy_stencil_to_r32(&plane, &stencil).unwrap();
        let kept = runner.read_image(&stencil, 256 * 256 * 4).unwrap();
        for i in [steps, plane, stencil] {
            runner.destroy_image(i);
        }
        let step = f32::from_bits(0x3780_0080);
        let bad = (0..=u16::MAX)
            .filter(|&n| depth[usize::from(n)] != (f32::from(n) * step).to_bits())
            .count();
        assert_eq!(bad, 0, "first {:x?}", &depth[..4]);
        assert!(kept.chunks_exact(4).all(|c| c == [9, 0, 0, 0]));
    }

    #[test]
    fn copy_regions_for_data_uses_depth_4bpe_for_d32s8() {
        let img = GpuImage {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            depth_stencil_attachment_view: None,
            alt_views: [None, None],
            format: vk::Format::D32_SFLOAT_S8_UINT,
            width: 1280,
            height: 720,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: false,
            pooled_slot: None,
            components: Default::default(),
            twin_format: None,
            twin: None,
            swizzled: None,
            block_views: [None, None],
            atomic_views: [None, None],
        };
        let r = copy_regions_for_data(&img, 1280 * 720 * 4, 1);
        assert_eq!(r.len(), 1);
        assert_eq!(
            r[0].image_subresource.aspect_mask,
            vk::ImageAspectFlags::DEPTH
        );
        assert_eq!(r[0].buffer_offset, 0);
        assert_eq!(r[0].image_extent.width, 1280);
        assert_eq!(r[0].image_extent.height, 720);
        assert!(copy_regions(&img, 1280 * 720 * 4, 1).is_empty());
    }
}

#[cfg(test)]
mod staging_pool_tests {
    use crate::runner::ComputeRunner;

    /// What a scene's textures come in with is still there for the next batch
    /// of them: run G298 spent a quarter of its time allocating it again.
    #[test]
    fn a_burst_of_uploads_allocates_once() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let burst = || {
            let held: Vec<_> = (0..100)
                .map(|_| runner.acquire_staging_buffer(2 << 20).unwrap())
                .collect();
            let of: std::collections::HashSet<u64> = held
                .iter()
                .map(|b| ash::vk::Handle::as_raw(b.buffer))
                .collect();
            for b in held {
                runner.recycle_staging_buffer(b);
            }
            of
        };
        let start = std::time::Instant::now();
        let first = burst();
        let made = start.elapsed();
        let start = std::time::Instant::now();
        assert_eq!(burst(), first);
        println!("200 MiB in 100: {made:?} new, {:?} kept", start.elapsed());
        runner.emergency_reclaim();
        assert!(runner.staging_pool.lock().unwrap().is_empty());
    }

    /// A pool full of sizes no upload asks for still takes the one in use.
    #[test]
    fn a_full_staging_pool_keeps_the_size_in_use() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        // Held together, then given back: 32 buffers of 2 MiB, 64 MiB.
        let big: Vec<_> = (0..32)
            .map(|_| runner.acquire_staging_buffer(2 << 20).unwrap())
            .collect();
        for buf in big {
            runner.recycle_staging_buffer(buf);
        }
        let start = std::time::Instant::now();
        let mut handles = std::collections::HashSet::new();
        for _ in 0..200 {
            let buf = runner.acquire_staging_buffer(8 << 10).unwrap();
            handles.insert(ash::vk::Handle::as_raw(buf.buffer));
            runner.recycle_staging_buffer(buf);
        }
        println!("200 uploads of 8 KiB: {:?}", start.elapsed());
        let pool = runner.staging_pool.lock().unwrap();
        assert!(pool.iter().any(|(b, _)| b.0.size == 8 << 10));
        assert!(pool.iter().map(|(b, _)| b.0.size).sum::<u64>() <= 256 << 20);
        drop(pool);
        assert_eq!(handles.len(), 1, "allocated again for every upload");
    }
}

#[cfg(test)]
mod readback_memory_tests {
    use crate::runner::ComputeRunner;

    /// The CPU reads a read-back buffer in cached memory, and it is reused.
    #[test]
    fn read_backs_use_memory_the_cpu_reads_fast() {
        let Ok(runner) = ComputeRunner::new() else {
            assert!(!crate::context::require_gpu_from_env());
            return;
        };
        const LEN: usize = 8 << 20;
        let time = |buf: &crate::runner::BdaBuffer| {
            let t = std::time::Instant::now();
            for _ in 0..4 {
                // SAFETY: mapped, `LEN` long, no GPU work on it.
                let v = unsafe { buf.as_slice::<u8>(LEN).to_vec() };
                std::hint::black_box(v);
            }
            t.elapsed()
        };
        let upload = runner.alloc_bda_buffer(LEN as u64).unwrap();
        let back = runner.alloc_readback_buffer(LEN as u64).unwrap();
        let (slow, fast) = (time(&upload), time(&back));
        eprintln!("32 MiB read by the CPU: upload memory {slow:?}, read-back {fast:?}");
        let first = back.buffer;
        runner.free_bda_buffer(upload);
        runner.free_readback_buffer(back);
        let again = runner.alloc_readback_buffer(LEN as u64).unwrap();
        assert_eq!(again.buffer, first);
        runner.free_readback_buffer(again);
    }
}

#[cfg(test)]
mod bindings_room_tests {
    use super::*;
    use ash::vk::Handle;

    /// `cargo test --release -p strata-gpu bindings_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn bindings_cost() {
        // A draw's: twelve textures, and in the second the picked samplers.
        for (name, slots) in [
            ("12 textures", (0..12).collect::<Vec<u32>>()),
            (
                "12 and 32 samplers at 352",
                (0..12).chain(352..384).collect(),
            ),
        ] {
            let top = *slots.last().expect("some") as usize + 1;
            let time = |room: bool| {
                let t = std::time::Instant::now();
                for _ in 0..200_000 {
                    let mut b = ImageBindings::default();
                    if room {
                        b.reserve(top, 0);
                    }
                    for &i in std::hint::black_box(&slots) {
                        b.set_texture(i, vk::ImageView::from_raw(1), None);
                    }
                    std::hint::black_box(&b);
                }
                t.elapsed().as_nanos() / 200_000
            };
            println!(
                "{name}: {} ns, room made first {} ns",
                time(false),
                time(true)
            );
        }
    }
}

#[cfg(test)]
mod image_spares_tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn key(w: u32, h: u32, format: vk::Format) -> ImageSpareKey {
        ImageSpareKey::from_spec(&ImageSpec {
            format,
            width: w,
            height: h,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: false,
            components: vk::ComponentMapping::default(),
        })
    }

    #[test]
    fn spares_key_match_lru_eviction_and_ttl() {
        assert_eq!(image_spares_cap_bytes_from(|_| Some("0".into())), 0);
        assert_eq!(
            image_spares_cap_bytes_from(|_| Some("64".into())),
            64 * 1024 * 1024
        );
        let t0 = Instant::now();
        let mut pool = Spares::<u32>::new(100, Duration::from_secs(5), 8);
        let k1 = key(64, 64, vk::Format::R8G8B8A8_UNORM);
        let k2 = key(128, 128, vk::Format::R8G8B8A8_UNORM);
        let k3 = key(32, 32, vk::Format::R16G16B16A16_SFLOAT);

        // Oversized item is immediately rejected.
        assert_eq!(pool.put(k1, 9, 101, t0), vec![9]);
        assert_eq!(pool.len(), 0);

        assert!(pool.put(k1, 1, 40, t0).is_empty());
        assert!(
            pool.put(k2, 2, 40, t0 + Duration::from_millis(10))
                .is_empty()
        );
        // Adding k3 (40) exceeds 100 -> evicts oldest (k1, 1).
        assert_eq!(pool.put(k3, 3, 40, t0 + Duration::from_millis(20)), vec![1]);
        assert_eq!(pool.used_bytes(), 80);

        // Key mismatch misses; key match hits.
        assert_eq!(pool.take(&k1, t0 + Duration::from_millis(30)).0, None);
        assert_eq!(pool.take(&k2, t0 + Duration::from_millis(30)).0, Some(2));

        // TTL expiry discards k3 after 5 s.
        let (hit, expired) = pool.take(&k3, t0 + Duration::from_secs(6));
        assert_eq!(hit, None);
        assert_eq!(expired, vec![3]);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn create_and_destroy_reuses_same_spec_image() {
        let Ok(runner) = ComputeRunner::new() else {
            return;
        };
        let spec = ImageSpec {
            format: vk::Format::R8G8B8A8_UNORM,
            width: 64,
            height: 64,
            shape: ImageShape::D2 { layers: 1 },
            mips: 1,
            storage: false,
            components: vk::ComponentMapping::default(),
        };
        let first = runner.create_image(&spec).unwrap();
        let first_handle = first.image;
        runner.destroy_image_now(first);
        let second = runner.create_image(&spec).unwrap();
        let reused = second.image == first_handle;
        runner.destroy_image_now(second);
        let cap = image_spares_cap_bytes();
        if cap > 0 {
            assert!(reused, "expected ImageSpares to recycle matching VkImage");
        }
    }
}
