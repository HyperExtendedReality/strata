//! Textures, ambient probes, upscaling, frame-generation, and rendering fixes.
//!
//! Consolidates Section 4 of `docs/MISSING_IMPROVEMENTS.md`:
//! 1. Smart BC texture mip capping & dynamic VRAM pressure step-down.
//! 2. Texture upload & lifecycle race fixes (slot hold, partial re-read, stale
//!    upload skip, small UAV host copy, decoration bake pre-upload, LUT bake
//!    watch + 3D linear null sampler, and readback buffer reuse).
//! 3. Ambient probe & reflection artifact fixes (near-surface probe replacement,
//!    magenta/neon-green/electric-blue garbage filter, RT-off air-probe light
//!    bounding, and reflection miss program omission).
//! 4. Upscaling & frame-generation (FSR SDK 2.3.0 fallback, DLSS scale-factor
//!    fallback, FSR 4 on RDNA 2/3 with automatic FSR 3 FG fallback, and
//!    ultrawide Series X resolution support).
//! 5. On-demand file-triggered frame target dump.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Duration;

use ash::vk;

// ============================================================================
// 1. Smart BC Texture Mip Capping & Dynamic VRAM Pressure Step-Down
// ============================================================================

/// Classification of a texture for smart BC mip capping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureUsageClass {
    /// Standard BC1/BC2/BC3/BC6H/BC7 world texture.
    WorldBc,
    /// Auxiliary BC4/BC5 normal, roughness, or mask map.
    AuxBc4Bc5,
    /// UI or HUD texture (never capped).
    UiHud,
    /// Non-power-of-two banner or loading artwork (never capped).
    NonPowerOfTwoBanner,
    /// Uncompressed or non-BC texture (never capped).
    Other,
}

/// Configuration for BC texture mip capping and dynamic VRAM pressure control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcMipCapConfig {
    /// Maximum dimension for world BC textures (default: 512).
    pub world_max_dim: u32,
    /// Maximum dimension for auxiliary BC4/BC5 textures (default: 256).
    pub aux_max_dim: u32,
    /// Dynamically step down an extra mip level when VRAM usage >= threshold.
    pub pressure_step_down: bool,
    /// VRAM usage percentage at which dynamic step-down engages (default: 90.0).
    pub pressure_threshold_pct: f32,
    /// Minimum effective dimension floor under pressure (default: 64).
    pub min_dim_floor: u32,
}

impl Default for BcMipCapConfig {
    fn default() -> Self {
        Self {
            world_max_dim: 512,
            aux_max_dim: 256,
            pressure_step_down: true,
            pressure_threshold_pct: 90.0,
            min_dim_floor: 64,
        }
    }
}

impl BcMipCapConfig {
    /// Loads configuration from `STRATA_TEXTURE_MAX_DIM`,
    /// `STRATA_TEXTURE_MAX_DIM_AUX`, and `STRATA_TEXTURE_PRESSURE_CAP`.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = crate::envx::var("STRATA_TEXTURE_MAX_DIM") {
            if let Ok(dim) = v.trim().parse::<u32>() {
                if dim >= 64 {
                    cfg.world_max_dim = dim;
                }
            }
        }
        if let Ok(v) = crate::envx::var("STRATA_TEXTURE_MAX_DIM_AUX") {
            if let Ok(dim) = v.trim().parse::<u32>() {
                if dim >= 64 {
                    cfg.aux_max_dim = dim;
                }
            }
        }
        if let Ok(v) = crate::envx::var("STRATA_TEXTURE_PRESSURE_CAP") {
            let trimmed = v.trim();
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
                cfg.pressure_step_down = false;
            } else if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
                cfg.pressure_step_down = true;
            }
        }
        cfg
    }
}

/// Classifies a texture for BC mip capping, skipping UI/HUD and non-POT banners.
pub fn classify_bc_texture(
    format: vk::Format,
    width: u32,
    height: u32,
    is_ui_hud: bool,
) -> TextureUsageClass {
    if is_ui_hud {
        return TextureUsageClass::UiHud;
    }
    let is_pot = width.is_power_of_two() && height.is_power_of_two();
    if !is_pot {
        return TextureUsageClass::NonPowerOfTwoBanner;
    }
    match format {
        vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK => TextureUsageClass::AuxBc4Bc5,
        vk::Format::BC1_RGB_UNORM_BLOCK
        | vk::Format::BC1_RGB_SRGB_BLOCK
        | vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => TextureUsageClass::WorldBc,
        _ => TextureUsageClass::Other,
    }
}

/// Computes the base mip level to drop to under `cfg` and current `vram_usage_pct`.
///
/// Returns `0` when no capping applies (UI/HUD, non-POT banners, uncompressed
/// textures, or textures already within the cap).
pub fn compute_capped_mip_base(
    cfg: &BcMipCapConfig,
    class: TextureUsageClass,
    width: u32,
    height: u32,
    mip_levels: u32,
    vram_usage_pct: f32,
) -> u32 {
    if mip_levels <= 1 {
        return 0;
    }
    let base_cap = match class {
        TextureUsageClass::WorldBc => cfg.world_max_dim,
        TextureUsageClass::AuxBc4Bc5 => cfg.aux_max_dim,
        TextureUsageClass::UiHud
        | TextureUsageClass::NonPowerOfTwoBanner
        | TextureUsageClass::Other => return 0,
    };

    let effective_cap = if cfg.pressure_step_down && vram_usage_pct >= cfg.pressure_threshold_pct {
        (base_cap / 2).max(cfg.min_dim_floor)
    } else {
        base_cap
    };

    let mut dim = width.max(height);
    let mut skip = 0u32;
    let max_skip = mip_levels.saturating_sub(1);
    while dim > effective_cap && skip < max_skip {
        dim = (dim / 2).max(1);
        skip += 1;
    }
    skip
}

// ============================================================================
// 2. Texture Upload & Lifecycle Race Fixes
// ============================================================================

/// Default frame interval for re-checking partly mapped textures without writes.
pub const PARTIAL_RECHECK_INTERVAL: u64 = 30;

/// Tracks a texture's descriptor slot hold, partial-mapping re-reads, and
/// host-write sequence numbers to eliminate upload/lifecycle races.
#[derive(Debug, Clone)]
pub struct TextureSlotLifecycle {
    /// Whether the descriptor slot is held until the first upload completes.
    pub slot_held: bool,
    /// Whether at least one upload has completed.
    pub uploaded: bool,
    /// Last frame in which a partly mapped texture was read.
    pub last_partial_read_frame: Option<u64>,
    /// Journal sequence when staging fill began.
    pub fill_began_seq: u64,
    /// Journal sequence when staging fill completed.
    pub filled_at_seq: u64,
    /// Latest host write sequence touching this texture's pages.
    pub last_host_write_seq: u64,
}

impl Default for TextureSlotLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureSlotLifecycle {
    /// Creates a new lifecycle tracker with the descriptor slot held until
    /// the first upload runs.
    pub fn new() -> Self {
        Self {
            slot_held: true,
            uploaded: false,
            last_partial_read_frame: None,
            fill_began_seq: 0,
            filled_at_seq: 0,
            last_host_write_seq: 0,
        }
    }

    /// Marks the first upload as completed, allowing the descriptor slot to be
    /// released if evicted later.
    pub fn mark_first_upload_complete(&mut self) {
        self.uploaded = true;
        self.slot_held = false;
    }

    /// Returns `true` only once the first upload has run and the slot is no
    /// longer held.
    pub fn can_release_slot(&self) -> bool {
        !self.slot_held && self.uploaded
    }

    /// Records the start and completion of a staging detile/fill pass.
    pub fn note_staging_fill(&mut self, began_seq: u64, completed_seq: u64) {
        self.fill_began_seq = began_seq;
        self.filled_at_seq = completed_seq;
    }

    /// Records a host write to this texture's backing memory.
    pub fn note_host_write(&mut self, write_seq: u64) {
        if write_seq > self.last_host_write_seq {
            self.last_host_write_seq = write_seq;
        }
    }

    /// Returns `true` if a recorded upload from `recorded_at_seq` is stale
    /// because a newer host write occurred after the staging buffer was filled.
    pub fn should_skip_recorded_upload(&self, recorded_at_seq: u64) -> bool {
        self.last_host_write_seq > self.filled_at_seq && self.last_host_write_seq > recorded_at_seq
    }
}

/// Returns whether a partly mapped texture last read in `last_read_frame` is
/// due to be re-read in `current_frame`.
///
/// When `partial_written_enabled` and `guard_saw_write` are both true, re-reads
/// on the very next frame (`current_frame != last`); otherwise falls back to
/// every [`PARTIAL_RECHECK_INTERVAL`] frames.
pub fn partial_read_due(
    last_read_frame: Option<u64>,
    current_frame: u64,
    guard_saw_write: bool,
    partial_written_enabled: bool,
) -> bool {
    match last_read_frame {
        None => true,
        Some(at) => {
            if partial_written_enabled && guard_saw_write {
                current_frame != at
            } else {
                current_frame >= at.saturating_add(PARTIAL_RECHECK_INTERVAL)
            }
        }
    }
}

/// Default byte threshold for small UAV textures that require an eager host
/// copy on view creation (256 KiB).
pub const SMALL_UAV_HOST_COPY_MAX_BYTES: u64 = 256 * 1024;

/// Returns `true` if a small UAV texture should eagerly allocate/ensure a host
/// copy when its UAV view is created.
pub fn needs_host_copy_on_uav_view(byte_size: u64, has_host_copy: bool) -> bool {
    !has_host_copy && byte_size > 0 && byte_size <= SMALL_UAV_HOST_COPY_MAX_BYTES
}

/// Coordinates one-shot decoration bake draws so their textures are pre-uploaded
/// and bypass the 30-frame partial-read throttle.
#[derive(Debug, Default, Clone)]
pub struct DecorationBakePreUpload {
    /// Whether a decoration bake pass is currently active.
    pub baking: bool,
    /// Texture IDs queued for exact pre-upload before the bake draw executes.
    pub pending_textures: Vec<u64>,
}

impl DecorationBakePreUpload {
    pub fn begin_bake(&mut self) {
        self.baking = true;
        self.pending_textures.clear();
    }

    pub fn queue_texture(&mut self, texture_id: u64) {
        if self.baking && !self.pending_textures.contains(&texture_id) {
            self.pending_textures.push(texture_id);
        }
    }

    /// Drains all textures that must be pre-uploaded before issuing the draw.
    pub fn take_pre_uploads(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.pending_textures)
    }

    pub fn end_bake(&mut self) {
        self.baking = false;
        self.pending_textures.clear();
    }

    /// Returns `true` if a decoration bake pass is currently active.
    pub fn is_baking(&self) -> bool {
        self.baking
    }
}

/// Unified runtime coordinator wiring [`TextureSlotLifecycle`] and
/// [`DecorationBakePreUpload`] into texture cache & submission paths.
#[derive(Debug, Default, Clone)]
pub struct TextureLifecycleRuntime {
    slots: HashMap<u64, TextureSlotLifecycle>,
    decoration_bake: DecorationBakePreUpload,
}

impl TextureLifecycleRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers (or fetches) a texture slot lifecycle tracker, holding the
    /// descriptor slot until its first upload completes.
    pub fn register_slot(&mut self, texture_id: u64) -> &mut TextureSlotLifecycle {
        self.slots.entry(texture_id).or_default()
    }

    /// Returns the lifecycle state for `texture_id`, if registered.
    pub fn slot(&self, texture_id: u64) -> Option<&TextureSlotLifecycle> {
        self.slots.get(&texture_id)
    }

    /// Records a staging fill window for `texture_id`.
    pub fn note_staging_fill(&mut self, texture_id: u64, began_seq: u64, completed_seq: u64) {
        self.register_slot(texture_id)
            .note_staging_fill(began_seq, completed_seq);
    }

    /// Records a host write sequence touching `texture_id`.
    pub fn note_host_write(&mut self, texture_id: u64, write_seq: u64) {
        self.register_slot(texture_id).note_host_write(write_seq);
    }

    /// Marks the first upload for `texture_id` complete, releasing the slot hold.
    pub fn mark_first_upload_complete(&mut self, texture_id: u64) {
        self.register_slot(texture_id).mark_first_upload_complete();
    }

    /// Returns `true` if `texture_id` may be evicted from its descriptor slot.
    pub fn can_release_slot(&self, texture_id: u64) -> bool {
        self.slots
            .get(&texture_id)
            .is_none_or(TextureSlotLifecycle::can_release_slot)
    }

    /// Returns `true` if a recorded upload at `recorded_at_seq` is stale.
    pub fn should_skip_recorded_upload(&self, texture_id: u64, recorded_at_seq: u64) -> bool {
        self.slots
            .get(&texture_id)
            .is_some_and(|s| s.should_skip_recorded_upload(recorded_at_seq))
    }

    /// Returns `true` if a partly mapped texture should be re-read on `current_frame`.
    /// Active decoration bakes bypass the partial-read throttle.
    pub fn is_partial_read_due(
        &mut self,
        texture_id: u64,
        current_frame: u64,
        guard_saw_write: bool,
        partial_written_enabled: bool,
    ) -> bool {
        if self.decoration_bake.is_baking() {
            self.decoration_bake.queue_texture(texture_id);
            return true;
        }
        let slot = self.register_slot(texture_id);
        let due = partial_read_due(
            slot.last_partial_read_frame,
            current_frame,
            guard_saw_write,
            partial_written_enabled,
        );
        if due {
            slot.last_partial_read_frame = Some(current_frame);
        }
        due
    }

    /// Removes a released texture slot from tracking.
    pub fn remove_slot(&mut self, texture_id: u64) -> Option<TextureSlotLifecycle> {
        self.slots.remove(&texture_id)
    }

    /// Begins a decoration bake pass.
    pub fn begin_decoration_bake(&mut self) {
        self.decoration_bake.begin_bake();
    }

    /// Queues a texture for exact pre-upload during an active decoration bake.
    pub fn queue_decoration_texture(&mut self, texture_id: u64) {
        self.decoration_bake.queue_texture(texture_id);
    }

    /// Drains textures requiring pre-upload before the bake draw executes.
    pub fn take_decoration_pre_uploads(&mut self) -> Vec<u64> {
        self.decoration_bake.take_pre_uploads()
    }

    /// Ends the active decoration bake pass.
    pub fn end_decoration_bake(&mut self) {
        self.decoration_bake.end_bake();
    }
}

// ============================================================================
// 2b. f118 (D24_UNORM_S8_UINT, formats 118..=120) Depth-UAV Colour Twin &
//     PlanePass Depth Writeback
// ============================================================================

/// Minimum DXGI/Xbox format ID for `f118` (`D24_UNORM_S8_UINT` family).
pub const F118_DEPTH_UAV_FORMAT_MIN: u32 = 118;
/// Maximum DXGI/Xbox format ID for `f118` (`D24_UNORM_S8_UINT` family).
pub const F118_DEPTH_UAV_FORMAT_MAX: u32 = 120;

/// Returns `true` if `format_id` is in the `f118` (`D24_UNORM_S8_UINT`, 118..=120)
/// depth-UAV family that requires a colour twin (`R32_UINT`) for compute UAV writes.
pub fn is_f118_depth_uav_format(format_id: u32) -> bool {
    (F118_DEPTH_UAV_FORMAT_MIN..=F118_DEPTH_UAV_FORMAT_MAX).contains(&format_id)
}

/// Packs a normalized 24-bit depth (`0.0..=1.0`) and 8-bit stencil into a
/// `D24_UNORM_S8_UINT` `R32_UINT` colour-twin word.
pub fn pack_d24_unorm_s8_uint(depth: f32, stencil: u8) -> u32 {
    let d24 = (depth.clamp(0.0, 1.0) * 16_777_215.0).round() as u32 & 0x00FF_FFFF;
    d24 | (u32::from(stencil) << 24)
}

/// Unpacks a `D24_UNORM_S8_UINT` `R32_UINT` colour-twin word into `(depth, stencil)`.
pub fn unpack_d24_unorm_s8_uint(word: u32) -> (f32, u8) {
    let d24 = (word & 0x00FF_FFFF) as f32 / 16_777_215.0;
    let stencil = (word >> 24) as u8;
    (d24, stencil)
}

/// Tracks a `D24_UNORM_S8_UINT` depth target paired with an `R32_UINT` colour twin
/// for compute UAV writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthUavColorTwin {
    /// Guest virtual address of the depth target.
    pub depth_va: u64,
    /// Original guest format ID (`118..=120`).
    pub guest_format: u32,
    /// Host Vulkan format of the colour twin (`R32_UINT`).
    pub twin_format: vk::Format,
    /// Dimensions `[width, height]`.
    pub extent: [u32; 2],
    /// Whether a compute UAV write has dirtied the colour twin since the last
    /// `PlanePass` depth writeback.
    pub dirty_for_plane_pass: bool,
    /// Number of `PlanePass` writebacks performed for this twin.
    pub writeback_count: u64,
}

/// A `PlanePass` depth writeback operation emitted before a `DepthFunc=EQUAL`
/// lighting pass reads the depth attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanePassWritebackOp {
    pub depth_va: u64,
    pub guest_format: u32,
    pub twin_format: vk::Format,
    pub extent: [u32; 2],
}

/// Manages `f118` (`D24_UNORM_S8_UINT`) depth-UAV colour twins and schedules
/// `PlanePass` depth writebacks for `DepthFunc=EQUAL` lighting passes.
#[derive(Debug, Default, Clone)]
pub struct DepthUavTwinTracker {
    twins: HashMap<u64, DepthUavColorTwin>,
}

impl DepthUavTwinTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a colour twin if `guest_format` is in `118..=120`.
    /// Returns `Some(&DepthUavColorTwin)` when a twin is created or updated.
    pub fn ensure_twin(
        &mut self,
        depth_va: u64,
        guest_format: u32,
        extent: [u32; 2],
    ) -> Option<&DepthUavColorTwin> {
        if !is_f118_depth_uav_format(guest_format) || depth_va == 0 {
            return None;
        }
        let entry = self.twins.entry(depth_va).or_insert(DepthUavColorTwin {
            depth_va,
            guest_format,
            twin_format: vk::Format::R32_UINT,
            extent,
            dirty_for_plane_pass: false,
            writeback_count: 0,
        });
        entry.guest_format = guest_format;
        entry.extent = extent;
        Some(entry)
    }

    /// Marks the colour twin for `depth_va` dirty after a compute UAV write.
    pub fn note_uav_write(&mut self, depth_va: u64) -> bool {
        if let Some(twin) = self.twins.get_mut(&depth_va) {
            twin.dirty_for_plane_pass = true;
            true
        } else {
            false
        }
    }

    /// If `depth_va` has a dirty `f118` colour twin and `depth_func_equal` is true
    /// (or `force` is true), emits a [`PlanePassWritebackOp`] and clears the dirty flag.
    pub fn take_plane_pass_writeback(
        &mut self,
        depth_va: u64,
        depth_func_equal: bool,
        force: bool,
    ) -> Option<PlanePassWritebackOp> {
        if !depth_func_equal && !force {
            return None;
        }
        let twin = self.twins.get_mut(&depth_va)?;
        if !twin.dirty_for_plane_pass {
            return None;
        }
        twin.dirty_for_plane_pass = false;
        twin.writeback_count += 1;
        Some(PlanePassWritebackOp {
            depth_va: twin.depth_va,
            guest_format: twin.guest_format,
            twin_format: twin.twin_format,
            extent: twin.extent,
        })
    }

    /// Returns the tracked twin for `depth_va`, if any.
    pub fn get(&self, depth_va: u64) -> Option<&DepthUavColorTwin> {
        self.twins.get(&depth_va)
    }
}

/// A shader's role in the colour-grading LUT pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorGradingRole {
    /// Final tone-map pixel shader reading the 3D LUT (`PS_ToneMap_*`).
    ToneMap,
    /// Compute shader baking or blending the 3D LUT (`CS_BakeACES*`, `CS_BakeCES*`, `CS_LUT3D*`).
    Bake,
}

/// Classifies a shader container by stage and embedded program name.
pub fn classify_color_grading_shader(stage: &str, bytes: &[u8]) -> Option<ColorGradingRole> {
    let has = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
    match stage {
        "pixel" if has(b"PS_ToneMap_") => Some(ColorGradingRole::ToneMap),
        "compute"
            if [&b"CS_BakeACES"[..], b"CS_BakeCES", b"CS_LUT3D"]
                .iter()
                .any(|n| has(n)) =>
        {
            Some(ColorGradingRole::Bake)
        }
        _ => None,
    }
}

/// Summary emitted at the world's first frame by [`LutBakeWatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LutWatchReport {
    pub frame: u64,
    pub tone_map_binding: String,
    pub bakes_ran_frame: u64,
    pub bakes_dropped_frame: u64,
    pub bakes_ran_total: u64,
    pub bakes_dropped_total: u64,
    pub dropped_hashes: Vec<String>,
    pub bake_wait: bool,
    pub null_3d_linear: bool,
}

/// Monitors 3D LUT bake dispatches and null-sampler 3D linear fallback.
#[derive(Debug, Clone)]
pub struct LutBakeWatch {
    pub bake_wait: bool,
    pub null_3d_linear: bool,
    ran_total: u64,
    dropped_total: u64,
    ran_before: u64,
    dropped_before: u64,
    dropped_hashes: Vec<String>,
    tone_map_binding: Option<String>,
    reported: bool,
}

impl Default for LutBakeWatch {
    fn default() -> Self {
        Self::new(false, false)
    }
}

impl LutBakeWatch {
    pub fn new(bake_wait: bool, null_3d_linear: bool) -> Self {
        Self {
            bake_wait,
            null_3d_linear,
            ran_total: 0,
            dropped_total: 0,
            ran_before: 0,
            dropped_before: 0,
            dropped_hashes: Vec::new(),
            tone_map_binding: None,
            reported: false,
        }
    }

    pub fn from_env() -> Self {
        let bake_wait = crate::envx::var_os("STRATA_LUT_BAKE_WAIT").is_some_and(|v| v == "1");
        let null_3d_linear =
            crate::envx::var_os("STRATA_NULL_SAMPLER_3D_LINEAR").is_some_and(|v| v == "1");
        Self::new(bake_wait, null_3d_linear)
    }

    pub fn note_bake(&mut self, ran: bool, hash: &str) {
        if ran {
            self.ran_total += 1;
            return;
        }
        self.dropped_total += 1;
        if self.dropped_hashes.len() < 8 && !self.dropped_hashes.iter().any(|h| h == hash) {
            self.dropped_hashes.push(hash.to_owned());
        }
    }

    pub fn note_tone_map(&mut self, binding_summary: String) {
        if !self.reported {
            self.tone_map_binding = Some(binding_summary);
        }
    }

    /// Returns `true` when a null sampler slot paired with a 3D texture should
    /// be promoted to a linear sampler to prevent colour banding.
    pub fn should_use_linear_null_sampler(
        &self,
        reads_3d_texture: bool,
        has_sampler: bool,
    ) -> bool {
        self.null_3d_linear && reads_3d_texture && !has_sampler
    }

    /// Called at present; emits a one-time report on the world's first frame.
    pub fn on_present(&mut self, frame: u64, is_world_frame: bool) -> Option<LutWatchReport> {
        let ran_frame = self.ran_total - self.ran_before;
        let dropped_frame = self.dropped_total - self.dropped_before;
        self.ran_before = self.ran_total;
        self.dropped_before = self.dropped_total;
        if !is_world_frame || self.reported {
            return None;
        }
        self.reported = true;
        Some(LutWatchReport {
            frame,
            tone_map_binding: self
                .tone_map_binding
                .take()
                .unwrap_or_else(|| "not drawn yet".to_owned()),
            bakes_ran_frame: ran_frame,
            bakes_dropped_frame: dropped_frame,
            bakes_ran_total: self.ran_total,
            bakes_dropped_total: self.dropped_total,
            dropped_hashes: self.dropped_hashes.clone(),
            bake_wait: self.bake_wait,
            null_3d_linear: self.null_3d_linear,
        })
    }
}

/// Human-readable name for a D3D12 sampler filter bitmask.
pub fn d3d12_filter_name(filter: i32) -> String {
    let base = filter & 0x7f;
    let word = match base {
        0x00 => "point",
        0x15 => "linear",
        0x14 => "linear-mip-point",
        0x55 | 0x54 => "aniso",
        _ => "mixed",
    };
    if filter & !0x7f == 0 {
        word.to_owned()
    } else {
        format!("{word}+{:#x}", filter & !0x7f)
    }
}

/// Reusable texture readback buffer entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadbackBufferEntry {
    pub id: u64,
    pub byte_size: u64,
    pub last_used_frame: u64,
}

/// Pool that reuses texture readback staging buffers instead of reallocating
/// per readback.
#[derive(Debug, Default)]
pub struct ReadbackBufferPool {
    free: VecDeque<ReadbackBufferEntry>,
    next_id: u64,
    pub reuse_hits: u64,
    pub allocations: u64,
}

impl ReadbackBufferPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquires a pooled buffer of at least `min_bytes` (and at most 2x
    /// `min_bytes` to avoid excessive waste), or allocates a new entry.
    pub fn acquire(&mut self, min_bytes: u64, current_frame: u64) -> ReadbackBufferEntry {
        let max_acceptable = min_bytes.saturating_mul(2).max(min_bytes);
        if let Some(pos) = self
            .free
            .iter()
            .position(|e| e.byte_size >= min_bytes && e.byte_size <= max_acceptable)
        {
            let mut entry = self.free.remove(pos).expect("valid index");
            entry.last_used_frame = current_frame;
            self.reuse_hits += 1;
            return entry;
        }
        self.next_id += 1;
        self.allocations += 1;
        ReadbackBufferEntry {
            id: self.next_id,
            byte_size: min_bytes,
            last_used_frame: current_frame,
        }
    }

    /// Returns a completed readback buffer to the pool for reuse.
    pub fn release(&mut self, mut entry: ReadbackBufferEntry, current_frame: u64) {
        entry.last_used_frame = current_frame;
        self.free.push_back(entry);
    }

    /// Drops pooled buffers that have been idle for more than `max_idle_frames`.
    pub fn trim_idle(&mut self, current_frame: u64, max_idle_frames: u64) -> usize {
        let before = self.free.len();
        self.free
            .retain(|e| current_frame.saturating_sub(e.last_used_frame) <= max_idle_frames);
        before - self.free.len()
    }

    pub fn pooled_count(&self) -> usize {
        self.free.len()
    }
}

// ============================================================================
// 3. Ambient Probe & Reflection Artifact Fixes
// ============================================================================

/// Configuration for ambient probe sanitization and RT-off air-probe bounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientProbeConfig {
    /// Enables near-surface probe replacement and bright-cell clamping (`STRATA_AMBIENT_CLEAN`).
    pub clean_near_surface: bool,
    /// Garbage probe filter aggressiveness (`STRATA_AMBIENT_FILTER`, default `2.0`).
    /// `<= 0.5` disables filtering; `> 1.5` also filters electric-blue spikes.
    pub filter_level: f32,
    /// Whether electric-blue probe filtering is enabled when `filter_level > 1.5`.
    pub filter_blue: bool,
    /// Distance threshold below which a stale probe is replaced by the surface estimate.
    pub near_surface_distance: f32,
    /// Maximum age (frames) before a near-surface probe is considered stale.
    pub max_stale_age_frames: u32,
    /// Maximum air-probe luminance when hardware RT is disabled.
    pub rt_off_air_probe_max_luma: f32,
}

impl Default for AmbientProbeConfig {
    fn default() -> Self {
        Self {
            clean_near_surface: false,
            filter_level: 2.0,
            filter_blue: true,
            near_surface_distance: 0.15,
            max_stale_age_frames: 4,
            rt_off_air_probe_max_luma: 4.0,
        }
    }
}

impl AmbientProbeConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if crate::envx::var_os("STRATA_AMBIENT_CLEAN").is_some_and(|v| v == "1") {
            cfg.clean_near_surface = true;
        }
        if let Ok(v) = crate::envx::var("STRATA_AMBIENT_FILTER") {
            if let Ok(parsed) = v.trim().parse::<f32>() {
                if parsed.is_finite() && parsed >= 0.0 {
                    cfg.filter_level = parsed;
                }
            }
        }
        cfg
    }
}

const LUMA_WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Returns `true` if `rgb` matches known magenta, neon-green, or electric-blue
/// garbage probe artifacts.
pub fn is_garbage_probe(rgb: [f32; 3], filter_level: f32, filter_blue: bool) -> bool {
    if filter_level <= 0.5 {
        return false;
    }
    let [r, g, b] = rgb;
    if !r.is_finite() || !g.is_finite() || !b.is_finite() {
        return true;
    }
    // Magenta garbage
    if g < 0.5 * r.min(b) && r.max(b) > 0.02 {
        return true;
    }
    // Neon-green garbage
    if g > 1.8 * r.max(b) && g > 0.05 {
        return true;
    }
    // Electric-blue garbage
    if filter_blue && filter_level > 1.5 && b > 2.5 * g && b > r && b > 0.02 {
        return true;
    }
    false
}

/// Sanitizes an ambient probe colour:
/// - Replaces stale near-surface probes (e.g. faces/hair) with `fallback_estimate`
///   when `clean_near_surface` is enabled.
/// - Zeroes NaN/Inf, negative, garbage-chroma, and extreme spike probes.
/// - Applies soft luminance roll-off against `cap` (and bounds air probes when RT is off).
pub fn sanitize_ambient_probe(
    cfg: &AmbientProbeConfig,
    probe_rgb: [f32; 3],
    fallback_estimate: [f32; 3],
    surface_distance: f32,
    age_frames: u32,
    cap: f32,
    is_air_probe: bool,
    rt_enabled: bool,
) -> [f32; 3] {
    let mut c = if cfg.clean_near_surface
        && surface_distance < cfg.near_surface_distance
        && age_frames > cfg.max_stale_age_frames
    {
        fallback_estimate
    } else {
        probe_rgb
    };

    if c.iter().any(|v| !v.is_finite()) {
        return [0.0; 3];
    }
    c = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];

    if is_garbage_probe(c, cfg.filter_level, cfg.filter_blue) {
        return [0.0; 3];
    }

    let effective_cap = if is_air_probe && !rt_enabled {
        cap.max(1e-6).min(cfg.rt_off_air_probe_max_luma)
    } else {
        cap.max(1e-6)
    };

    let cmax = c[0].max(c[1]).max(c[2]);
    let cmin = c[0].min(c[1]).min(c[2]);
    if cmax > 6.0 * effective_cap && cmin < 0.05 * cmax {
        return [0.0; 3];
    }

    let luma = (c[0] * LUMA_WEIGHTS[0] + c[1] * LUMA_WEIGHTS[1] + c[2] * LUMA_WEIGHTS[2]).max(0.0);
    let scale = 1.0 / (1.0 + luma / effective_cap);
    [c[0] * scale, c[1] * scale, c[2] * scale]
}

/// Surface category for reflection miss-program omission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflectionSurfaceKind {
    Opaque,
    Transparent,
    WaterOrMirror,
}

/// Returns `true` when the reflection miss shader should be omitted to prevent
/// skybox/neon leak artifacts on opaque and transparent surfaces.
pub fn should_omit_reflection_miss(surface: ReflectionSurfaceKind) -> bool {
    matches!(
        surface,
        ReflectionSurfaceKind::Opaque | ReflectionSurfaceKind::Transparent
    )
}

// ============================================================================
// 4. Upscaling & Frame-Gen (FSR SDK 2.3.0, DLSS fallback, FSR4/FSR3, Ultrawide)
// ============================================================================

/// Standard upscaler quality modes shared by DLSS and FidelityFX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerMode {
    Dlaa,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl UpscalerMode {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "dlaa" | "native" => Self::Dlaa,
            "quality" => Self::Quality,
            "balanced" => Self::Balanced,
            "performance" => Self::Performance,
            "ultraperformance" | "ultra-performance" | "ultra_performance" => {
                Self::UltraPerformance
            }
            _ => return None,
        })
    }

    pub fn scale(self) -> f32 {
        match self {
            Self::Dlaa => 1.0,
            Self::Quality => 2.0 / 3.0,
            Self::Balanced => 0.58,
            Self::Performance => 0.5,
            Self::UltraPerformance => 1.0 / 3.0,
        }
    }

    pub fn ffx_mode(self) -> u8 {
        match self {
            Self::Dlaa => 0,
            Self::Quality => 1,
            Self::Balanced => 2,
            Self::Performance => 3,
            Self::UltraPerformance => 4,
        }
    }

    pub fn render_size(self, output: [u32; 2]) -> [u32; 2] {
        output.map(|v| (v as f32 * self.scale()) as u32)
    }

    /// DLSS scale-factor fallback: maps an arbitrary render/output resolution
    /// ratio to the closest supported DLSS quality mode.
    pub fn from_render_ratio(render: [u32; 2], output: [u32; 2]) -> Self {
        if output[0] == 0 || output[1] == 0 {
            return Self::Quality;
        }
        let ratio = (render[0] as f32 / output[0] as f32)
            .min(render[1] as f32 / output[1] as f32)
            .clamp(0.0, 1.0);
        let candidates = [
            Self::Dlaa,
            Self::Quality,
            Self::Balanced,
            Self::Performance,
            Self::UltraPerformance,
        ];
        candidates
            .into_iter()
            .min_by(|a, b| {
                (a.scale() - ratio)
                    .abs()
                    .total_cmp(&(b.scale() - ratio).abs())
            })
            .unwrap_or(Self::Quality)
    }
}

/// FidelityFX swapchain API versions tried newest-first:
/// SDK 2.4.0 (`4.0.0`), then SDK 2.3.0 (`3.1.7`).
pub const FFX_SWAPCHAIN_VERSIONS: [u32; 2] = [4 << 22, (3 << 22) | (1 << 12) | 7];

/// FidelityFX `FFX_API_RETURN_ERROR_PARAMETER` status code.
pub const FFX_ERROR_PARAMETER: u32 = 6;

/// Negotiates the FidelityFX swapchain version, falling back from SDK 2.4.0 to
/// SDK 2.3.0 when the loaded DLL rejects the newer version with `ERROR_PARAMETER`.
pub fn negotiate_ffx_swapchain_version<F>(mut try_create: F) -> Result<u32, u32>
where
    F: FnMut(u32) -> u32,
{
    let mut last_err = FFX_ERROR_PARAMETER;
    for version in FFX_SWAPCHAIN_VERSIONS {
        let rc = try_create(version);
        if rc == 0 {
            return Ok(version);
        }
        last_err = rc;
        if rc != FFX_ERROR_PARAMETER {
            return Err(rc);
        }
    }
    Err(last_err)
}

/// AMD GPU architecture generation for FSR 4 / FSR 3 FG capability selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdGpuGen {
    Rdna2,
    Rdna3,
    Rdna4,
    Other,
}

/// Selected upscaling and frame-generation backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscaleBackend {
    Fsr4,
    Fsr3,
    Dlss,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameGenBackend {
    Fsr4Fg,
    Fsr3Fg,
    DlssFg,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpscaleFrameGenPlan {
    pub upscale: UpscaleBackend,
    pub frame_gen: FrameGenBackend,
}

/// Resolves FSR 4 on RDNA 2/3 with automatic FSR 3 Frame Generation fallback.
pub fn plan_amd_fsr_stack(
    gpu: AmdGpuGen,
    want_fsr4: bool,
    want_frame_gen: bool,
    fsr4_fg_supported: bool,
) -> UpscaleFrameGenPlan {
    let upscale =
        if want_fsr4 && matches!(gpu, AmdGpuGen::Rdna2 | AmdGpuGen::Rdna3 | AmdGpuGen::Rdna4) {
            UpscaleBackend::Fsr4
        } else {
            UpscaleBackend::Fsr3
        };

    let frame_gen = if !want_frame_gen {
        FrameGenBackend::None
    } else if matches!(gpu, AmdGpuGen::Rdna4) && fsr4_fg_supported {
        FrameGenBackend::Fsr4Fg
    } else {
        // RDNA 2/3 (or when FSR 4 FG is unavailable) automatically fall back to FSR 3 FG.
        FrameGenBackend::Fsr3Fg
    };

    UpscaleFrameGenPlan { upscale, frame_gen }
}

/// Recommended FSR 4 inference precision for an AMD GPU generation:
/// RDNA 4 has native FP8 WMMA hardware, while RDNA 2/3 uses INT8 FSR 4.
pub fn recommended_fsr4_precision(gpu: AmdGpuGen) -> crate::framegen::Fsr4Precision {
    match gpu {
        AmdGpuGen::Rdna4 => crate::framegen::Fsr4Precision::Fp8,
        AmdGpuGen::Rdna2 | AmdGpuGen::Rdna3 => crate::framegen::Fsr4Precision::Int8,
        _ => crate::framegen::Fsr4Precision::Auto,
    }
}

/// Ultrawide Series X display profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UltrawideProfile {
    pub is_ultrawide: bool,
    pub aspect_ratio: f32,
    pub aligned_output: [u32; 2],
}

/// Detects ultrawide output resolutions (aspect ratio >= 2.2) and aligns
/// extents to 8-pixel boundaries for compute/FG passes.
pub fn resolve_ultrawide_profile(output: [u32; 2]) -> UltrawideProfile {
    let [w, h] = output;
    let aspect_ratio = if h > 0 {
        w as f32 / h as f32
    } else {
        16.0 / 9.0
    };
    let is_ultrawide = aspect_ratio >= 2.2;
    let aligned_output = [w & !7, h & !7];
    UltrawideProfile {
        is_ultrawide,
        aspect_ratio,
        aligned_output,
    }
}

// ============================================================================
// 5. On-Demand File-Triggered Frame Target Dump
// ============================================================================

/// Default present polling interval for `STRATA_DUMP_ON` trigger file checks.
pub const DUMP_TRIGGER_POLL_EVERY: u64 = 15;

/// File-triggered one-shot frame target dump controller.
#[derive(Debug, Clone)]
pub struct FrameTargetDumpTrigger {
    pub trigger_file: Option<PathBuf>,
    pub min_work: u64,
    pub max_frames: u64,
    pub after: Duration,
    pub poll_every: u64,
    presents: u64,
    armed: bool,
    dumped_frames: u64,
}

impl FrameTargetDumpTrigger {
    pub fn new(
        trigger_file: Option<PathBuf>,
        min_work: u64,
        max_frames: u64,
        after: Duration,
    ) -> Self {
        Self {
            trigger_file,
            min_work,
            max_frames,
            after,
            poll_every: DUMP_TRIGGER_POLL_EVERY,
            presents: 0,
            armed: false,
            dumped_frames: 0,
        }
    }

    pub fn from_env(min_work: u64, max_frames: u64, after: Duration) -> Self {
        let trigger_file = crate::envx::var("STRATA_DUMP_ON")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from);
        Self::new(trigger_file, min_work, max_frames, after)
    }

    /// Checks whether the trigger file appeared and atomically removes it so
    /// the dump fires once.
    fn poll_trigger_file(path: &Path, present_idx: u64, poll_every: u64) -> bool {
        let interval = poll_every.max(1);
        present_idx % interval == 0 && std::fs::remove_file(path).is_ok()
    }

    /// Evaluates at frame end whether this frame's render targets should be dumped.
    pub fn on_frame_end(&mut self, work: u64, elapsed: Duration) -> bool {
        let present_idx = self.presents;
        self.presents += 1;

        if let Some(ref path) = self.trigger_file {
            if !self.armed {
                if !Self::poll_trigger_file(path, present_idx, self.poll_every) {
                    return false;
                }
                self.armed = true;
            }
        }

        if work >= self.min_work && self.dumped_frames < self.max_frames && elapsed >= self.after {
            self.dumped_frames += 1;
            if self.dumped_frames >= self.max_frames {
                self.armed = false;
            }
            true
        } else {
            false
        }
    }

    pub fn dumped_frames(&self) -> u64 {
        self.dumped_frames
    }
}

// ============================================================================
// 6. U2: D24_UNORM_S8_UINT Emulation & AMD Dynamic-Rendering Depth Fallback
// ============================================================================

/// Policy governing `D24_UNORM_S8_UINT` emulation on GPUs (such as AMD/RADV)
/// that do not natively support `VK_FORMAT_D24_UNORM_S8_UINT` (U2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D24S8EmulationPolicy {
    pub native_d24_s8_supported: bool,
    pub is_amd_windows: bool,
}

impl D24S8EmulationPolicy {
    /// Returns the backing Vulkan depth/stencil format for a guest `D24_UNORM_S8_UINT` target.
    pub fn backing_format(&self, requested: vk::Format) -> vk::Format {
        if requested == vk::Format::D24_UNORM_S8_UINT && !self.native_d24_s8_supported {
            vk::Format::D32_SFLOAT_S8_UINT
        } else {
            requested
        }
    }

    /// Returns `true` when fragment depth must be quantized to 24-bit unorm and
    /// `depth24_convert` compute conversion must run on readback/alias.
    pub fn needs_d24_quantize_and_convert(&self, requested: vk::Format) -> bool {
        requested == vk::Format::D24_UNORM_S8_UINT && !self.native_d24_s8_supported
    }

    /// Returns `true` when AMD Windows dynamic rendering must fall back to a
    /// legacy `VkRenderPass` + `VkFramebuffer` because `base_array_layer > 0`.
    pub fn needs_legacy_render_pass_for_depth(&self, base_array_layer: u32) -> bool {
        self.is_amd_windows && base_array_layer > 0
    }
}

/// Cache key for legacy `VkRenderPass` fallback when AMD Windows dynamic
/// rendering encounters a depth attachment with `base_array_layer > 0` (U2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LegacyRenderPassKey {
    pub depth_format: vk::Format,
    pub base_array_layer: u32,
    pub sample_count: u32,
    pub load_op: vk::AttachmentLoadOp,
    pub store_op: vk::AttachmentStoreOp,
}

// ============================================================================
// 7. U3: Submission-Prelude Texture Upload Queue & Small UAV Host Copy Plan
// ============================================================================

/// A texture upload deferred into the submission prelude to avoid RX 9070 XT
/// frame-order flickering and skip stale uploads when the host wrote after recording (U3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreludeTextureUpload {
    pub texture_id: u64,
    pub recorded_at_seq: u64,
    pub byte_size: u64,
    pub is_small_uav: bool,
}

/// Queues title texture uploads for execution in the submission prelude,
/// filtering out stale uploads (cutscene face corruption fix) and tagging
/// small UAV textures for eager host copies (U3).
#[derive(Debug, Default, Clone)]
pub struct SubmissionPreludeTextureQueue {
    pending: Vec<PreludeTextureUpload>,
    pub skipped_stale: u64,
    pub small_uav_host_copies: u64,
}

impl SubmissionPreludeTextureQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(&mut self, upload: PreludeTextureUpload) {
        if needs_host_copy_on_uav_view(upload.byte_size, false) && upload.is_small_uav {
            self.small_uav_host_copies += 1;
        }
        self.pending.push(upload);
    }

    /// Drains uploads ready for the submission prelude, dropping any upload
    /// superseded by a newer host write in `lifecycle` (cutscene face fix).
    pub fn drain_for_prelude(
        &mut self,
        lifecycle: &TextureLifecycleRuntime,
    ) -> Vec<PreludeTextureUpload> {
        let mut ready = Vec::with_capacity(self.pending.len());
        for u in self.pending.drain(..) {
            if lifecycle.should_skip_recorded_upload(u.texture_id, u.recorded_at_seq) {
                self.skipped_stale += 1;
            } else {
                ready.push(u);
            }
        }
        ready
    }
}

// ============================================================================
// 8. U4: RADV Probe-Resolve Filters, Day-Room Veil, Glitter Alpha & Mirror Tie
// ============================================================================

/// Extended opt-in ambient/glitter/day-room visual fix switches (U4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientVisualFixesConfig {
    /// Opt-in RADV neon-green probe filter (`STRATA_AMBIENT_GREEN`).
    pub filter_radv_green: bool,
    /// Opt-in RADV electric-blue probe filter (`STRATA_AMBIENT_BLUE`).
    pub filter_radv_blue: bool,
    /// Minimum alpha threshold for floor/particle glitter suppression (`STRATA_AMBIENT_ALPHA`).
    pub ambient_alpha_min: f32,
    /// Maximum luminance for ray-less air probes ("day room veil" fix).
    pub day_room_veil_max_luma: f32,
}

impl Default for AmbientVisualFixesConfig {
    fn default() -> Self {
        Self {
            filter_radv_green: false,
            filter_radv_blue: false,
            ambient_alpha_min: 0.0,
            day_room_veil_max_luma: 2.5,
        }
    }
}

impl AmbientVisualFixesConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if crate::envx::var_os("STRATA_AMBIENT_GREEN").is_some_and(|v| v == "1") {
            cfg.filter_radv_green = true;
        }
        if crate::envx::var_os("STRATA_AMBIENT_BLUE").is_some_and(|v| v == "1") {
            cfg.filter_radv_blue = true;
        }
        if let Ok(v) = crate::envx::var("STRATA_AMBIENT_ALPHA") {
            if let Ok(a) = v.trim().parse::<f32>() {
                if a.is_finite() && (0.0..=1.0).contains(&a) {
                    cfg.ambient_alpha_min = a;
                }
            }
        }
        cfg
    }
}

/// Bounds ray-less air-probe radiance to eliminate the "day room veil" washout (U4).
pub fn bound_day_room_air_probe(
    rgb: [f32; 3],
    sky_visibility: f32,
    max_veil_luma: f32,
) -> [f32; 3] {
    let vis = sky_visibility.clamp(0.0, 1.0);
    let cap = (max_veil_luma * (0.25 + 0.75 * vis)).max(1e-4);
    let luma =
        (rgb[0] * LUMA_WEIGHTS[0] + rgb[1] * LUMA_WEIGHTS[1] + rgb[2] * LUMA_WEIGHTS[2]).max(0.0);
    if luma > cap {
        let s = cap / luma;
        [rgb[0] * s, rgb[1] * s, rgb[2] * s]
    } else {
        rgb
    }
}

/// Suppresses floor/particle glitter by clamping sub-threshold ambient alpha to 0 (U4).
pub fn sanitize_ambient_alpha(rgba: [f32; 4], alpha_min: f32) -> [f32; 4] {
    if !rgba[3].is_finite() || rgba[3] < alpha_min {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        rgba
    }
}

/// Ties mirror reflection mask and sky dome updates to the same frame index
/// to prevent 1-frame mirror lag/flicker (U4).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MirrorFrameTieTracker {
    pub mirror_mask_frame: Option<u64>,
    pub sky_frame: Option<u64>,
}

impl MirrorFrameTieTracker {
    pub fn record_mirror_mask(&mut self, frame: u64) {
        self.mirror_mask_frame = Some(frame);
    }

    pub fn record_sky(&mut self, frame: u64) {
        self.sky_frame = Some(frame);
    }

    /// Returns `true` only when mirror mask and sky dome belong to the same frame.
    pub fn is_synchronized(&self, current_frame: u64) -> bool {
        self.mirror_mask_frame == Some(current_frame) && self.sky_frame == Some(current_frame)
    }
}

// ============================================================================
// 9. U5: Bake-Shader Source Admission Past VRAM Limits
// ============================================================================

/// Admits bake-shader source textures past normal VRAM budget limits so
/// decoration and LUT bakes never sample evicted/black textures (U5).
#[derive(Debug, Default, Clone)]
pub struct BakeSourceAdmission {
    pub admitted_over_budget: u64,
}

impl BakeSourceAdmission {
    pub fn should_admit(
        &mut self,
        is_bake_source: bool,
        vram_used_bytes: u64,
        vram_budget_bytes: u64,
        texture_bytes: u64,
    ) -> bool {
        if vram_used_bytes.saturating_add(texture_bytes) <= vram_budget_bytes {
            return true;
        }
        if is_bake_source {
            self.admitted_over_budget += 1;
            true
        } else {
            false
        }
    }
}

// ============================================================================
// 10. U7: Runtime Texture-Replacement Mods Registry
// ============================================================================

/// A registered texture replacement mod entry (U7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureModEntry {
    pub content_hash: u64,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
}

/// Runtime texture-replacement mod registry mapping content hashes to
/// replacement assets from `mods/textures/` (U7).
#[derive(Debug, Default, Clone)]
pub struct TextureModRegistry {
    entries: HashMap<u64, TextureModEntry>,
    pub hits: u64,
    pub misses: u64,
}

impl TextureModRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, entry: TextureModEntry) {
        self.entries.insert(entry.content_hash, entry);
    }

    pub fn lookup(
        &mut self,
        content_hash: u64,
        expected_format: vk::Format,
    ) -> Option<&TextureModEntry> {
        if let Some(entry) = self.entries.get(&content_hash) {
            if entry.format == expected_format {
                self.hits += 1;
                return Some(entry);
            }
        }
        self.misses += 1;
        None
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc_mip_capping_and_vram_pressure_step_down() {
        let cfg = BcMipCapConfig::default();

        // World BC7 2048x2048 -> capped to 512 (skip 2 mips) at normal VRAM
        let world = classify_bc_texture(vk::Format::BC7_UNORM_BLOCK, 2048, 2048, false);
        assert_eq!(world, TextureUsageClass::WorldBc);
        assert_eq!(
            compute_capped_mip_base(&cfg, world, 2048, 2048, 12, 70.0),
            2
        );
        // Under >=90% VRAM pressure -> steps down to 256 (skip 3 mips)
        assert_eq!(
            compute_capped_mip_base(&cfg, world, 2048, 2048, 12, 92.0),
            3
        );

        // Aux BC5 1024x1024 -> capped to 256 (skip 2 mips), 128 under pressure (skip 3)
        let aux = classify_bc_texture(vk::Format::BC5_UNORM_BLOCK, 1024, 1024, false);
        assert_eq!(aux, TextureUsageClass::AuxBc4Bc5);
        assert_eq!(compute_capped_mip_base(&cfg, aux, 1024, 1024, 11, 50.0), 2);
        assert_eq!(compute_capped_mip_base(&cfg, aux, 1024, 1024, 11, 90.0), 3);

        // UI/HUD and non-POT banners are never capped
        let ui = classify_bc_texture(vk::Format::BC7_UNORM_BLOCK, 2048, 2048, true);
        assert_eq!(ui, TextureUsageClass::UiHud);
        assert_eq!(compute_capped_mip_base(&cfg, ui, 2048, 2048, 12, 99.0), 0);

        let banner = classify_bc_texture(vk::Format::BC7_UNORM_BLOCK, 1920, 1080, false);
        assert_eq!(banner, TextureUsageClass::NonPowerOfTwoBanner);
        assert_eq!(
            compute_capped_mip_base(&cfg, banner, 1920, 1080, 11, 99.0),
            0
        );
    }

    #[test]
    fn texture_slot_lifecycle_and_partial_read() {
        let mut lc = TextureSlotLifecycle::new();
        assert!(!lc.can_release_slot());
        lc.mark_first_upload_complete();
        assert!(lc.can_release_slot());

        lc.note_staging_fill(10, 12);
        assert!(!lc.should_skip_recorded_upload(12));
        lc.note_host_write(15);
        assert!(lc.should_skip_recorded_upload(12));
        assert!(!lc.should_skip_recorded_upload(15));

        // Partly mapped texture re-reads next frame when guard saw write
        assert!(partial_read_due(None, 1, false, true));
        assert!(!partial_read_due(Some(10), 10, true, true));
        assert!(partial_read_due(Some(10), 11, true, true));
        assert!(!partial_read_due(Some(10), 11, false, true));
        assert!(partial_read_due(Some(10), 40, false, true));

        // Small UAV host copy check
        assert!(needs_host_copy_on_uav_view(64 * 1024, false));
        assert!(!needs_host_copy_on_uav_view(64 * 1024, true));
        assert!(!needs_host_copy_on_uav_view(1024 * 1024, false));
    }

    #[test]
    fn decoration_bake_and_lut_watch() {
        let mut bake = DecorationBakePreUpload::default();
        bake.begin_bake();
        bake.queue_texture(42);
        bake.queue_texture(42);
        bake.queue_texture(99);
        assert_eq!(bake.take_pre_uploads(), vec![42, 99]);
        bake.end_bake();

        assert_eq!(
            classify_color_grading_shader("pixel", b"..\0PS_ToneMap_c4fa8d83\0.."),
            Some(ColorGradingRole::ToneMap)
        );
        assert_eq!(
            classify_color_grading_shader("compute", b"CS_BakeACESWithGamutCompressLUT"),
            Some(ColorGradingRole::Bake)
        );
        assert_eq!(
            classify_color_grading_shader("compute", b"CS_LUT3DBlend16"),
            Some(ColorGradingRole::Bake)
        );
        assert_eq!(
            classify_color_grading_shader("pixel", b"CS_LUT3DBlend16"),
            None
        );

        let mut watch = LutBakeWatch::new(true, true);
        assert!(watch.should_use_linear_null_sampler(true, false));
        assert!(!watch.should_use_linear_null_sampler(true, true));
        assert!(!watch.should_use_linear_null_sampler(false, false));

        watch.note_bake(true, "h1");
        watch.note_bake(false, "h2");
        watch.note_tone_map("lut=3d sampler=linear".to_owned());
        assert!(watch.on_present(1, false).is_none());
        let report = watch.on_present(2, true).expect("first world frame report");
        assert_eq!(report.bakes_ran_total, 1);
        assert_eq!(report.bakes_dropped_total, 1);
        assert_eq!(report.dropped_hashes, vec!["h2"]);
        assert!(watch.on_present(3, true).is_none());

        assert_eq!(d3d12_filter_name(0x00), "point");
        assert_eq!(d3d12_filter_name(0x15), "linear");
        assert_eq!(d3d12_filter_name(0x55), "aniso");
        assert_eq!(d3d12_filter_name(0x95), "linear+0x80");
    }

    #[test]
    fn readback_buffer_pool_reuses_and_trims() {
        let mut pool = ReadbackBufferPool::new();
        let b1 = pool.acquire(65536, 1);
        assert_eq!(pool.allocations, 1);
        pool.release(b1.clone(), 2);

        let b2 = pool.acquire(60000, 3);
        assert_eq!(b2.id, b1.id);
        assert_eq!(pool.reuse_hits, 1);
        pool.release(b2, 4);

        assert_eq!(pool.trim_idle(10, 10), 0);
        assert_eq!(pool.trim_idle(20, 10), 1);
        assert_eq!(pool.pooled_count(), 0);
    }

    #[test]
    fn ambient_probe_sanitization_and_reflection_miss() {
        let mut cfg = AmbientProbeConfig::default();
        cfg.clean_near_surface = true;

        // Near-surface stale probe replaced by fallback estimate
        let replaced = sanitize_ambient_probe(
            &cfg,
            [10.0, 10.0, 10.0],
            [0.4, 0.4, 0.4],
            0.05,
            10,
            2.0,
            false,
            true,
        );
        assert!(replaced[0] > 0.2 && replaced[0] < 0.4);

        // Neon-green, magenta, and electric-blue garbage probes zeroed
        assert_eq!(
            sanitize_ambient_probe(&cfg, [0.05, 0.8, 0.05], [0.0; 3], 1.0, 0, 2.0, false, true),
            [0.0; 3]
        );
        assert_eq!(
            sanitize_ambient_probe(&cfg, [0.5, 0.05, 0.5], [0.0; 3], 1.0, 0, 2.0, false, true),
            [0.0; 3]
        );
        assert_eq!(
            sanitize_ambient_probe(&cfg, [0.05, 0.05, 0.5], [0.0; 3], 1.0, 0, 2.0, false, true),
            [0.0; 3]
        );

        // RT-off air probe bounded
        let bounded = sanitize_ambient_probe(
            &cfg,
            [50.0, 50.0, 50.0],
            [0.0; 3],
            5.0,
            0,
            100.0,
            true,
            false,
        );
        assert!(bounded[0] < cfg.rt_off_air_probe_max_luma);

        assert!(should_omit_reflection_miss(ReflectionSurfaceKind::Opaque));
        assert!(should_omit_reflection_miss(
            ReflectionSurfaceKind::Transparent
        ));
        assert!(!should_omit_reflection_miss(
            ReflectionSurfaceKind::WaterOrMirror
        ));
    }

    #[test]
    fn upscaling_fsr_fallback_and_ultrawide() {
        // DLSS scale-factor fallback
        assert_eq!(
            UpscalerMode::from_render_ratio([1280, 720], [1920, 1080]),
            UpscalerMode::Quality
        );
        assert_eq!(
            UpscalerMode::from_render_ratio([960, 540], [1920, 1080]),
            UpscalerMode::Performance
        );

        // FSR SDK 2.4.0 -> 2.3.0 fallback on ERROR_PARAMETER
        let mut tried = Vec::new();
        let negotiated = negotiate_ffx_swapchain_version(|v| {
            tried.push(v);
            if v == FFX_SWAPCHAIN_VERSIONS[0] {
                FFX_ERROR_PARAMETER
            } else {
                0
            }
        });
        assert_eq!(negotiated, Ok(FFX_SWAPCHAIN_VERSIONS[1]));
        assert_eq!(tried.len(), 2);

        // FSR 4 on RDNA 2/3 with automatic FSR 3 FG fallback
        let rdna3 = plan_amd_fsr_stack(AmdGpuGen::Rdna3, true, true, false);
        assert_eq!(rdna3.upscale, UpscaleBackend::Fsr4);
        assert_eq!(rdna3.frame_gen, FrameGenBackend::Fsr3Fg);

        let rdna4 = plan_amd_fsr_stack(AmdGpuGen::Rdna4, true, true, true);
        assert_eq!(rdna4.upscale, UpscaleBackend::Fsr4);
        assert_eq!(rdna4.frame_gen, FrameGenBackend::Fsr4Fg);

        // Ultrawide Series X detection
        let uw = resolve_ultrawide_profile([3440, 1440]);
        assert!(uw.is_ultrawide);
        assert_eq!(uw.aligned_output, [3440, 1440]);
        let std169 = resolve_ultrawide_profile([1920, 1080]);
        assert!(!std169.is_ultrawide);
    }

    #[test]
    fn file_triggered_frame_target_dump() {
        let dir = std::env::temp_dir();
        let trigger_path = dir.join(format!(
            "strata_dump_trigger_test_{}.flag",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&trigger_path);

        let mut trigger =
            FrameTargetDumpTrigger::new(Some(trigger_path.clone()), 10, 2, Duration::from_secs(1));
        trigger.poll_every = 2;

        // File absent -> does not dump
        assert!(!trigger.on_frame_end(20, Duration::from_secs(5)));
        assert!(!trigger.on_frame_end(20, Duration::from_secs(5)));

        // Create trigger file; present_idx=2 is divisible by poll_every=2
        std::fs::write(&trigger_path, b"1").expect("write trigger file");
        assert!(trigger.on_frame_end(20, Duration::from_secs(5)));
        assert!(!trigger_path.exists(), "trigger file should be removed");
        assert!(trigger.on_frame_end(20, Duration::from_secs(5)));
        // max_frames=2 reached -> disarms
        assert!(!trigger.on_frame_end(20, Duration::from_secs(5)));
        assert_eq!(trigger.dumped_frames(), 2);
    }

    #[test]
    fn texture_lifecycle_runtime_and_decoration_bake_wiring() {
        let mut rt = TextureLifecycleRuntime::new();
        rt.register_slot(42);
        assert!(!rt.can_release_slot(42));

        rt.note_staging_fill(42, 10, 12);
        rt.note_host_write(42, 15);
        assert!(rt.should_skip_recorded_upload(42, 14));
        assert!(!rt.should_skip_recorded_upload(42, 15));

        rt.mark_first_upload_complete(42);
        assert!(rt.can_release_slot(42));

        // Partial read throttling vs decoration bake bypass
        assert!(rt.is_partial_read_due(42, 100, false, true));
        assert!(!rt.is_partial_read_due(42, 101, false, true));
        rt.begin_decoration_bake();
        assert!(rt.is_partial_read_due(42, 101, false, true));
        rt.queue_decoration_texture(99);
        assert_eq!(rt.take_decoration_pre_uploads(), vec![42, 99]);
        rt.end_decoration_bake();
        assert!(rt.remove_slot(42).is_some());
    }

    #[test]
    fn f118_depth_uav_color_twin_and_plane_pass_writeback() {
        assert!(!is_f118_depth_uav_format(117));
        assert!(is_f118_depth_uav_format(118));
        assert!(is_f118_depth_uav_format(119));
        assert!(is_f118_depth_uav_format(120));
        assert!(!is_f118_depth_uav_format(121));

        let packed = pack_d24_unorm_s8_uint(0.5, 0xA5);
        let (d, s) = unpack_d24_unorm_s8_uint(packed);
        assert!((d - 0.5).abs() < 1e-6);
        assert_eq!(s, 0xA5);

        let mut tracker = DepthUavTwinTracker::new();
        assert!(tracker.ensure_twin(0x8000_0000, 40, [1920, 1080]).is_none());
        let twin = tracker
            .ensure_twin(0x8000_0000, 118, [1920, 1080])
            .expect("f118 twin created");
        assert_eq!(twin.twin_format, vk::Format::R32_UINT);
        assert!(!twin.dirty_for_plane_pass);

        assert!(tracker.note_uav_write(0x8000_0000));
        // Non-EQUAL depth pass does not trigger writeback unless forced
        assert!(
            tracker
                .take_plane_pass_writeback(0x8000_0000, false, false)
                .is_none()
        );
        // DepthFunc=EQUAL lighting pass triggers PlanePass writeback
        let op = tracker
            .take_plane_pass_writeback(0x8000_0000, true, false)
            .expect("PlanePass writeback emitted");
        assert_eq!(op.depth_va, 0x8000_0000);
        assert_eq!(op.guest_format, 118);
        assert_eq!(op.extent, [1920, 1080]);
        // Second call without another UAV write is a no-op
        assert!(
            tracker
                .take_plane_pass_writeback(0x8000_0000, true, false)
                .is_none()
        );
        assert_eq!(tracker.get(0x8000_0000).unwrap().writeback_count, 1);
    }

    #[test]
    fn u2_d24s8_emulation_and_amd_legacy_render_pass() {
        let amd = D24S8EmulationPolicy {
            native_d24_s8_supported: false,
            is_amd_windows: true,
        };
        assert_eq!(
            amd.backing_format(vk::Format::D24_UNORM_S8_UINT),
            vk::Format::D32_SFLOAT_S8_UINT
        );
        assert!(amd.needs_d24_quantize_and_convert(vk::Format::D24_UNORM_S8_UINT));
        assert!(!amd.needs_legacy_render_pass_for_depth(0));
        assert!(amd.needs_legacy_render_pass_for_depth(1));

        let nv = D24S8EmulationPolicy {
            native_d24_s8_supported: true,
            is_amd_windows: false,
        };
        assert_eq!(
            nv.backing_format(vk::Format::D24_UNORM_S8_UINT),
            vk::Format::D24_UNORM_S8_UINT
        );
        assert!(!nv.needs_d24_quantize_and_convert(vk::Format::D24_UNORM_S8_UINT));
        assert!(!nv.needs_legacy_render_pass_for_depth(2));
    }

    #[test]
    fn u3_prelude_texture_queue_skips_stale_and_counts_small_uav() {
        let mut lc = TextureLifecycleRuntime::new();
        lc.note_staging_fill(10, 1, 2);
        lc.note_host_write(10, 5); // host wrote after list recorded at seq 3

        let mut q = SubmissionPreludeTextureQueue::new();
        q.enqueue(PreludeTextureUpload {
            texture_id: 10,
            recorded_at_seq: 3,
            byte_size: 65536,
            is_small_uav: false,
        });
        q.enqueue(PreludeTextureUpload {
            texture_id: 20,
            recorded_at_seq: 3,
            byte_size: 32768,
            is_small_uav: true,
        });
        let ready = q.drain_for_prelude(&lc);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].texture_id, 20);
        assert_eq!(q.skipped_stale, 1);
        assert_eq!(q.small_uav_host_copies, 1);
    }

    #[test]
    fn u4_day_room_veil_glitter_alpha_and_mirror_tie() {
        let bounded = bound_day_room_air_probe([10.0, 10.0, 10.0], 0.0, 2.0);
        assert!(bounded[0] <= 0.51);
        assert_eq!(
            sanitize_ambient_alpha([1.0, 1.0, 1.0, 0.02], 0.05),
            [0.0; 4]
        );
        assert_eq!(
            sanitize_ambient_alpha([1.0, 1.0, 1.0, 0.5], 0.05),
            [1.0, 1.0, 1.0, 0.5]
        );

        let mut mirror = MirrorFrameTieTracker::default();
        mirror.record_mirror_mask(42);
        assert!(!mirror.is_synchronized(42));
        mirror.record_sky(42);
        assert!(mirror.is_synchronized(42));
    }

    #[test]
    fn u5_bake_source_admission_and_u7_texture_mods() {
        let mut adm = BakeSourceAdmission::default();
        assert!(!adm.should_admit(false, 900, 1000, 200));
        assert!(adm.should_admit(true, 900, 1000, 200));
        assert_eq!(adm.admitted_over_budget, 1);

        let mut mods = TextureModRegistry::new();
        mods.register(TextureModEntry {
            content_hash: 0xABCD_1234,
            path: PathBuf::from("mods/textures/road_hd.dds"),
            width: 2048,
            height: 2048,
            format: vk::Format::BC7_UNORM_BLOCK,
        });
        assert!(
            mods.lookup(0xABCD_1234, vk::Format::BC7_UNORM_BLOCK)
                .is_some()
        );
        assert!(
            mods.lookup(0xABCD_1234, vk::Format::BC1_RGBA_UNORM_BLOCK)
                .is_none()
        );
        assert_eq!(mods.hits, 1);
        assert_eq!(mods.misses, 1);
    }
}

/// Safe texture show policy (`STRATA_SAFE_TEXTURE_SHOW`) and partly-mapped
/// next-frame re-read (`STRATA_PARTIAL_WRITTEN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafeTextureShowPolicy {
    /// Auto-enabled when dedicated VRAM is `<= 4.5 GiB` (4608 MiB).
    pub safe_texture_show: bool,
    /// Re-read partly mapped textures on the frame following a write.
    pub partial_written_reread: bool,
}

impl SafeTextureShowPolicy {
    pub const AUTO_ENABLE_VRAM_MIB: u64 = 4608;

    pub fn for_vram_mib(vram_mib: u64) -> Self {
        let safe_texture_show = crate::envx::var("STRATA_SAFE_TEXTURE_SHOW")
            .map(|v| v.trim() != "0")
            .unwrap_or(vram_mib <= Self::AUTO_ENABLE_VRAM_MIB);
        let partial_written_reread = crate::envx::var("STRATA_PARTIAL_WRITTEN")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self {
            safe_texture_show,
            partial_written_reread,
        }
    }
}

/// Per-texture L0 residency & partial-write state preventing 1-frame black textures.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostTextureShowState {
    pub in_l0: bool,
    pub uploaded_after_frame: u64,
    pub partial_write_frame: Option<u64>,
}

impl HostTextureShowState {
    pub fn should_reread_next_frame(
        &self,
        current_frame: u64,
        policy: SafeTextureShowPolicy,
    ) -> bool {
        policy.partial_written_reread
            && self
                .partial_write_frame
                .is_some_and(|f| current_frame == f.saturating_add(1))
    }
}

/// Visual & rendering correctness toggles:
/// - Sample-mask LOD dithered fade
/// - Reflection & particle ambient clamping (`STRATA_REFLECT_MOST`, `STRATA_AMBIENT_ALPHA`)
/// - `-MotionBlur` toggle (off by default to prevent sub-30fps block smear)
/// - Small UAV texture host copy threshold
/// - Flip-Model / HDR10 presentation & presenter lock release before base-plane present
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisualCorrectnessConfig {
    pub sample_mask_lod_fade: bool,
    pub reflect_most_ratio: f32,
    pub ambient_alpha_clamp: f32,
    pub motion_blur_enabled: bool,
    pub small_uav_host_copy_max_bytes: u64,
    pub flip_model_hdr10: bool,
    pub release_presenter_lock_before_present: bool,
}

impl Default for VisualCorrectnessConfig {
    fn default() -> Self {
        let reflect_most_ratio = crate::envx::var("STRATA_REFLECT_MOST")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.5)
            .clamp(0.0, 4.0);
        let ambient_alpha_clamp = crate::envx::var("STRATA_AMBIENT_ALPHA")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 4.0);
        Self {
            sample_mask_lod_fade: true,
            reflect_most_ratio,
            ambient_alpha_clamp,
            motion_blur_enabled: false,
            small_uav_host_copy_max_bytes: 256 * 1024,
            flip_model_hdr10: true,
            release_presenter_lock_before_present: true,
        }
    }
}

impl VisualCorrectnessConfig {
    /// Clamp reflection radiance to `reflect_most_ratio * room_ambient`
    /// (fixes glowing white eyes / oily wood).
    pub fn clamp_reflection(&self, reflection: f32, room_ambient: f32) -> f32 {
        let cap = (room_ambient.max(0.0)) * self.reflect_most_ratio;
        reflection.min(cap)
    }

    /// Clamp particle/dust lighting to surrounding ambient.
    pub fn clamp_particle_ambient(&self, particle_light: f32, surrounding_ambient: f32) -> f32 {
        let cap = (surrounding_ambient.max(0.0)) * self.ambient_alpha_clamp;
        particle_light.min(cap)
    }

    /// Returns `true` if a small UAV texture should use a direct host copy.
    pub fn use_small_uav_host_copy(&self, byte_size: u64) -> bool {
        byte_size > 0 && byte_size <= self.small_uav_host_copy_max_bytes
    }
}

#[cfg(test)]
mod visual_correctness_tests {
    use super::*;

    #[test]
    fn safe_texture_show_auto_enables_on_4gb_and_clamps_reflections() {
        let p4 = SafeTextureShowPolicy::for_vram_mib(4096);
        assert!(p4.safe_texture_show);
        assert!(p4.partial_written_reread);

        let tex = HostTextureShowState {
            in_l0: true,
            uploaded_after_frame: 10,
            partial_write_frame: Some(10),
        };
        assert!(tex.should_reread_next_frame(11, p4));
        assert!(!tex.should_reread_next_frame(12, p4));

        let vis = VisualCorrectnessConfig::default();
        assert!(!vis.motion_blur_enabled);
        assert!(vis.sample_mask_lod_fade);
        assert!(vis.release_presenter_lock_before_present);
        assert!((vis.clamp_reflection(2.0, 0.8) - 0.4).abs() < 1e-6);
        assert!((vis.clamp_particle_ambient(3.0, 0.5) - 0.5).abs() < 1e-6);
        assert!(vis.use_small_uav_host_copy(65_536));
    }
}
