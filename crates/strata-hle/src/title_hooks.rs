//! Title streaming, submission, quality, RT GI preset, cheat, CBV-ring, and
//! Skip-to-IIS (`STRATA_SKIP_TO_IIS`) runtime hooks.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Returns whether `STRATA_SKIP_TO_IIS=1` is enabled to bypass intro movies
/// and jump straight to the Initial Interactive Screen (IIS).
pub fn skip_to_iis_enabled() -> bool {
    crate::envx::var("STRATA_SKIP_TO_IIS")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Global loading-screen DirectStorage hold controller (`load_hold.rs`).
pub fn global_load_hold_gate() -> &'static crate::load_hold::LoadHoldController {
    static GATE: std::sync::OnceLock<crate::load_hold::LoadHoldController> =
        std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let enabled = crate::envx::var("STRATA_LOAD_HOLD")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off"
                )
            })
            .unwrap_or(true);
        crate::load_hold::LoadHoldController::new(enabled, std::time::Duration::from_secs(15))
    })
}

/// Guards an indirect compute dispatch against out-of-bounds/degenerate args.
pub fn guard_indirect_dispatch(
    args: &mut crate::indirect_guard::DispatchIndirectArgs,
) -> crate::indirect_guard::GuardAction {
    crate::indirect_guard::guard_dispatch_args(
        args,
        &crate::indirect_guard::IndirectGuardLimits::default(),
    )
}

/// Production D3D12.X submission sanitizer wiring all `indirect_guard` helpers
/// (dispatch/draw arg clamping, split dispatch chains, residency priority, fence
/// flags, command-signature nodeMask/pointer validation, and `ResolveQueryData` clamping).
#[derive(Debug, Default)]
pub struct TitleSubmissionGuard {
    chain_guard: std::sync::Mutex<crate::indirect_guard::SplitDispatchChainGuard>,
}

impl TitleSubmissionGuard {
    pub fn new(limits: crate::indirect_guard::IndirectGuardLimits) -> Self {
        Self {
            chain_guard: std::sync::Mutex::new(
                crate::indirect_guard::SplitDispatchChainGuard::new(limits),
            ),
        }
    }

    pub fn guard_dispatch(
        &self,
        args: &mut crate::indirect_guard::DispatchIndirectArgs,
    ) -> crate::indirect_guard::GuardAction {
        guard_indirect_dispatch(args)
    }

    pub fn guard_split_dispatch_chain(
        &self,
        chain: &mut [crate::indirect_guard::DispatchIndirectArgs],
    ) -> usize {
        self.chain_guard.lock().unwrap().guard_chain(chain)
    }

    pub fn guard_draw(
        &self,
        args: &mut crate::indirect_guard::DrawIndirectArgs,
    ) -> crate::indirect_guard::GuardAction {
        let limits = self.chain_guard.lock().unwrap().limits;
        crate::indirect_guard::guard_draw_args(args, &limits)
    }

    pub fn sanitize_residency_priority(&self, raw: u32) -> u32 {
        crate::indirect_guard::sanitize_residency_priority(raw)
    }

    pub fn sanitize_fence_flags(&self, raw: u32) -> u32 {
        crate::indirect_guard::sanitize_fence_flags(raw)
    }

    pub fn sanitize_command_signature(
        &self,
        riid_is_null: bool,
        ppv_is_null: bool,
        node_mask: u32,
    ) -> Result<u32, u32> {
        let _ = crate::indirect_guard::sanitize_command_signature_node_mask(node_mask);
        crate::indirect_guard::validate_command_signature_args(riid_is_null, ppv_is_null, node_mask)
    }

    pub fn sanitize_resolve_query(
        &self,
        start_index: u32,
        num_queries: u32,
        query_stride: u64,
        dst_offset: u64,
        dst_buffer_size: u64,
    ) -> Option<(u32, u32)> {
        crate::indirect_guard::sanitize_resolve_query_data(
            start_index,
            num_queries,
            query_stride,
            dst_offset,
            dst_buffer_size,
        )
    }
}

/// Process-wide D3D12.X submission guard singleton.
pub fn global_submission_guard() -> &'static TitleSubmissionGuard {
    static GUARD: std::sync::OnceLock<TitleSubmissionGuard> = std::sync::OnceLock::new();
    GUARD.get_or_init(|| {
        TitleSubmissionGuard::new(crate::indirect_guard::IndirectGuardLimits::default())
    })
}

/// Series S `.rdata` render-target pool budget (1277 MiB -> 2199 MiB when render scale > 2/3).
pub const SERIES_S_RT_POOL_OLD_BYTES: u32 = 1277 * 1024 * 1024;
pub const SERIES_S_RT_POOL_NEW_BYTES: u32 = 2199 * 1024 * 1024;
/// Series S 64 KiB page-heap immediate (`0x1290` = 297 MiB -> `0x2c60` = 710 MiB).
pub const SERIES_S_PAGE_HEAP_OLD_PAGES: u32 = 0x1290;
pub const SERIES_S_PAGE_HEAP_NEW_PAGES: u32 = 0x2c60;

/// Outcome of applying Series S > 720p native memory budget patches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeriesSNativeBudgetPatchResult {
    pub rt_pool_patched: bool,
    pub page_heap_patched: bool,
}

/// When Series S runs at `render_scale > 2/3` (e.g., 1080p), patches the `.rdata`
/// render-target pool (`1277` -> `2199` MiB) and the 64 KiB page-heap immediate
/// (`0x1290` -> `0x2c60`, 297 -> 710 MiB) to Series X/PS5 budgets so the title
/// does not hit its fatal OOM breakpoint.
pub fn apply_series_s_native_memory_budgets(
    image: &mut [u8],
    render_scale: f32,
    rt_pool_rva: Option<usize>,
    page_heap_imm_rva: Option<usize>,
) -> SeriesSNativeBudgetPatchResult {
    let mut res = SeriesSNativeBudgetPatchResult::default();
    if !(render_scale > (2.0 / 3.0)) {
        return res;
    }
    if let Some(rva) = rt_pool_rva
        && rva.checked_add(4).is_some_and(|end| end <= image.len())
    {
        let cur = u32::from_le_bytes(image[rva..rva + 4].try_into().unwrap());
        if cur == SERIES_S_RT_POOL_OLD_BYTES {
            image[rva..rva + 4].copy_from_slice(&SERIES_S_RT_POOL_NEW_BYTES.to_le_bytes());
            res.rt_pool_patched = true;
        }
    }
    if let Some(rva) = page_heap_imm_rva
        && rva.checked_add(4).is_some_and(|end| end <= image.len())
    {
        let cur = u32::from_le_bytes(image[rva..rva + 4].try_into().unwrap());
        if cur == SERIES_S_PAGE_HEAP_OLD_PAGES {
            image[rva..rva + 4].copy_from_slice(&SERIES_S_PAGE_HEAP_NEW_PAGES.to_le_bytes());
            res.page_heap_patched = true;
        }
    }
    res
}

/// Applies optional title image patches (e.g. `glass_ssr` when `STRATA_GLASS_SSR=1`,
/// `STRATA_RT_PRESET` GI preset bytes) and validates rel32 call-hook sites (`callhook.rs`).
pub fn apply_title_image_patches(image: &mut [u8], glass_ssr_site: Option<usize>) -> bool {
    let mut patched = false;
    if let Some(site) = glass_ssr_site
        && crate::glass_ssr::asked()
        && matches!(
            crate::glass_ssr::apply_to_slice(image, site),
            crate::glass_ssr::Patched::Done
        )
    {
        patched = true;
    }
    let (_, rt_patched) = crate::bvh_builder::apply_rt_preset_to_image(image, None);
    if rt_patched {
        patched = true;
    }
    patched
}

/// Encodes a rel32 `CALL` patch at `site_va` targeting `detour_va` via `callhook.rs`.
pub fn encode_title_call_detour(site_va: usize, detour_va: usize) -> Option<[u8; 5]> {
    crate::callhook::encode_rel32_call(site_va, detour_va)
}

/// CBV constant-ring alignment required by host D3D12/Vulkan hardware (256 B).
pub const CBV_RING_ALIGNMENT: usize = 256;

/// Aligns a title CBV ring offset up to the hardware 256-byte boundary.
#[inline]
pub const fn align_cbv_ring_offset(offset: usize) -> usize {
    (offset + (CBV_RING_ALIGNMENT - 1)) & !(CBV_RING_ALIGNMENT - 1)
}

/// Manages a 256-byte aligned constant-buffer ring for title CBV writes.
#[derive(Debug)]
pub struct ConstantRingHook {
    capacity: usize,
    head: AtomicU64,
    allocations: AtomicU64,
}

impl ConstantRingHook {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: align_cbv_ring_offset(capacity.max(CBV_RING_ALIGNMENT)),
            head: AtomicU64::new(0),
            allocations: AtomicU64::new(0),
        }
    }

    /// Allocates `size` bytes aligned to [`CBV_RING_ALIGNMENT`], wrapping to 0
    /// when the ring tail cannot fit the request.
    pub fn allocate(&self, size: usize) -> Option<usize> {
        let aligned = align_cbv_ring_offset(size.max(1));
        if aligned > self.capacity {
            return None;
        }
        let mut cur = self.head.load(Ordering::Relaxed) as usize;
        loop {
            let (start, next) = if cur + aligned <= self.capacity {
                (cur, cur + aligned)
            } else {
                (0, aligned)
            };
            match self.head.compare_exchange_weak(
                cur as u64,
                next as u64,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.allocations.fetch_add(1, Ordering::Relaxed);
                    return Some(start);
                }
                Err(actual) => cur = actual as usize,
            }
        }
    }

    pub fn allocations(&self) -> u64 {
        self.allocations.load(Ordering::Relaxed)
    }
}

/// Tracks in-flight texture streaming batches so completed batches are retired
/// before new ones are issued, preventing upload queue saturation.
#[derive(Debug)]
pub struct StreamPumpHook {
    max_in_flight: u32,
    in_flight: AtomicU32,
    retired_total: AtomicU64,
}

impl StreamPumpHook {
    pub fn new(max_in_flight: u32) -> Self {
        Self {
            max_in_flight: max_in_flight.max(1),
            in_flight: AtomicU32::new(0),
            retired_total: AtomicU64::new(0),
        }
    }

    /// Retires `completed` batches and returns whether a new batch can be issued.
    pub fn retire_and_can_issue(&self, completed: u32) -> bool {
        if completed > 0 {
            let _ = self
                .in_flight
                .try_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(completed))
                });
            self.retired_total
                .fetch_add(completed as u64, Ordering::Relaxed);
        }
        self.in_flight.load(Ordering::Acquire) < self.max_in_flight
    }

    /// Attempts to reserve a slot for a new streaming batch.
    pub fn try_issue(&self) -> bool {
        self.in_flight
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                (cur < self.max_in_flight).then_some(cur + 1)
            })
            .is_ok()
    }

    pub fn in_flight(&self) -> u32 {
        self.in_flight.load(Ordering::Acquire)
    }

    pub fn retired_total(&self) -> u64 {
        self.retired_total.load(Ordering::Relaxed)
    }
}

/// Merges adjacent cache-flush command lists into a single `ExecuteCommandListsX`
/// submission batch to cut per-list kernel/driver overhead.
#[derive(Debug, Default)]
pub struct SubmitMergeHook {
    merged_flushes: u64,
}

impl SubmitMergeHook {
    pub fn new() -> Self {
        Self::default()
    }

    /// Filters redundant consecutive cache-flush list handles (`flush_tag == true`),
    /// returning the compacted list handles to submit.
    pub fn merge_lists(&mut self, lists: &[(u64, bool)]) -> Vec<u64> {
        let mut out = Vec::with_capacity(lists.len());
        let mut last_was_flush = false;
        for &(handle, is_cache_flush) in lists {
            if is_cache_flush && last_was_flush {
                self.merged_flushes += 1;
                continue;
            }
            out.push(handle);
            last_was_flush = is_cache_flush;
        }
        out
    }

    pub fn merged_flushes(&self) -> u64 {
        self.merged_flushes
    }
}

/// Live-editable title quality and RT GI preset state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtGiPreset {
    Off = 0,
    Performance = 1,
    Quality = 2,
    Ultra = 3,
}

/// Live-editable title quality & cheat flags.
#[derive(Debug)]
pub struct TitleQualityAndCheats {
    rt_gi_preset: AtomicU32,
    lod_scale_pct: AtomicU32,
    /// Persistent small-object cull multiplier (`STRATA_SMALL_CULL`, stored as `f32::to_bits`).
    small_cull_bits: AtomicU32,
    /// Persistent vehicle LOD bias (`STRATA_VEHICLE_LOD_BIAS`, stored as `f32::to_bits`).
    vehicle_lod_bias_bits: AtomicU32,
    god_mode: AtomicBool,
    infinite_ammo: AtomicBool,
    never_wanted: AtomicBool,
}

impl Default for TitleQualityAndCheats {
    fn default() -> Self {
        Self {
            rt_gi_preset: AtomicU32::new(RtGiPreset::Performance as u32),
            lod_scale_pct: AtomicU32::new(100),
            small_cull_bits: AtomicU32::new(1.0f32.to_bits()),
            vehicle_lod_bias_bits: AtomicU32::new(0.0f32.to_bits()),
            god_mode: AtomicBool::new(false),
            infinite_ammo: AtomicBool::new(false),
            never_wanted: AtomicBool::new(false),
        }
    }
}

impl TitleQualityAndCheats {
    /// Initializes quality switches from environment (`STRATA_SMALL_CULL`,
    /// `STRATA_VEHICLE_LOD_BIAS`, with legacy `STRATA_*` fallbacks).
    pub fn from_env() -> Self {
        let cfg = Self::default();
        if let Some(v) = crate::envx::var("STRATA_SMALL_CULL")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
        {
            cfg.set_small_cull(v);
        }
        if let Some(v) = crate::envx::var("STRATA_VEHICLE_LOD_BIAS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
        {
            cfg.set_vehicle_lod_bias(v);
        }
        cfg
    }

    pub fn set_small_cull(&self, value: f32) {
        let clamped = if value.is_finite() {
            value.clamp(0.0, 16.0)
        } else {
            1.0
        };
        self.small_cull_bits
            .store(clamped.to_bits(), Ordering::Release);
    }

    pub fn small_cull(&self) -> f32 {
        f32::from_bits(self.small_cull_bits.load(Ordering::Acquire))
    }

    pub fn set_vehicle_lod_bias(&self, value: f32) {
        let clamped = if value.is_finite() {
            value.clamp(-8.0, 8.0)
        } else {
            0.0
        };
        self.vehicle_lod_bias_bits
            .store(clamped.to_bits(), Ordering::Release);
    }

    pub fn vehicle_lod_bias(&self) -> f32 {
        f32::from_bits(self.vehicle_lod_bias_bits.load(Ordering::Acquire))
    }
    pub fn set_rt_gi_preset(&self, preset: RtGiPreset) {
        self.rt_gi_preset.store(preset as u32, Ordering::Release);
    }

    pub fn rt_gi_preset(&self) -> RtGiPreset {
        match self.rt_gi_preset.load(Ordering::Acquire) {
            0 => RtGiPreset::Off,
            1 => RtGiPreset::Performance,
            2 => RtGiPreset::Quality,
            _ => RtGiPreset::Ultra,
        }
    }

    pub fn set_lod_scale_pct(&self, pct: u32) {
        self.lod_scale_pct
            .store(pct.clamp(25, 200), Ordering::Release);
    }

    pub fn lod_scale_pct(&self) -> u32 {
        self.lod_scale_pct.load(Ordering::Acquire)
    }

    pub fn set_god_mode(&self, enabled: bool) {
        self.god_mode.store(enabled, Ordering::Release);
    }

    pub fn god_mode(&self) -> bool {
        self.god_mode.load(Ordering::Acquire)
    }

    pub fn set_infinite_ammo(&self, enabled: bool) {
        self.infinite_ammo.store(enabled, Ordering::Release);
    }

    pub fn infinite_ammo(&self) -> bool {
        self.infinite_ammo.load(Ordering::Acquire)
    }

    pub fn set_never_wanted(&self, enabled: bool) {
        self.never_wanted.store(enabled, Ordering::Release);
    }

    pub fn never_wanted(&self) -> bool {
        self.never_wanted.load(Ordering::Acquire)
    }
}

/// UI plane & viewbox override parsed from `STRATA_UI_PLANE` and `STRATA_UI_VIEWBOX`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UiPlaneOverride {
    /// Whether the secondary UI swapchain plane is enabled (`STRATA_UI_PLANE=0` disables it).
    pub ui_plane_enabled: bool,
    /// Optional `[x, y, width, height]` viewbox override (`STRATA_UI_VIEWBOX=x,y,w,h`).
    pub viewbox: Option<[f32; 4]>,
}

impl Default for UiPlaneOverride {
    fn default() -> Self {
        Self::from_env()
    }
}

impl UiPlaneOverride {
    pub fn from_env() -> Self {
        let ui_plane_enabled = crate::envx::var("STRATA_UI_PLANE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                )
            })
            .unwrap_or(true);
        let viewbox = crate::envx::var("STRATA_UI_VIEWBOX").ok().and_then(|v| {
            let parts: Vec<f32> = v
                .split(',')
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .collect();
            if parts.len() == 4 && parts[2] > 0.0 && parts[3] > 0.0 {
                Some([parts[0], parts[1], parts[2], parts[3]])
            } else {
                None
            }
        });
        Self {
            ui_plane_enabled,
            viewbox,
        }
    }
}

/// Process-wide title hook bundle wired into `HleRuntime` and `present_frame`.
pub struct TitleHooksState {
    pub constant_ring: ConstantRingHook,
    pub stream_pump: StreamPumpHook,
    pub submit_merge: std::sync::Mutex<SubmitMergeHook>,
    pub quality_cheats: TitleQualityAndCheats,
    pub ui_plane: UiPlaneOverride,
}

impl Default for TitleHooksState {
    fn default() -> Self {
        Self {
            constant_ring: ConstantRingHook::new(4 * 1024 * 1024),
            stream_pump: StreamPumpHook::new(8),
            submit_merge: std::sync::Mutex::new(SubmitMergeHook::new()),
            quality_cheats: TitleQualityAndCheats::default(),
            ui_plane: UiPlaneOverride::from_env(),
        }
    }
}

/// Returns the global process-wide title hooks state.
pub fn global() -> &'static TitleHooksState {
    static STATE: std::sync::OnceLock<TitleHooksState> = std::sync::OnceLock::new();
    STATE.get_or_init(TitleHooksState::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cbv_ring_aligns_and_wraps() {
        assert_eq!(align_cbv_ring_offset(1), 256);
        assert_eq!(align_cbv_ring_offset(256), 256);
        assert_eq!(align_cbv_ring_offset(257), 512);

        let ring = ConstantRingHook::new(512);
        assert_eq!(ring.allocate(100), Some(0));
        assert_eq!(ring.allocate(100), Some(256));
        assert_eq!(ring.allocate(100), Some(0));
        assert_eq!(ring.allocate(1024), None);
        assert_eq!(ring.allocations(), 3);
    }

    #[test]
    fn stream_pump_retires_before_issuing() {
        let pump = StreamPumpHook::new(2);
        assert!(pump.try_issue());
        assert!(pump.try_issue());
        assert!(!pump.try_issue());
        assert!(pump.retire_and_can_issue(1));
        assert_eq!(pump.in_flight(), 1);
        assert_eq!(pump.retired_total(), 1);
    }

    #[test]
    fn submit_merge_compacts_adjacent_cache_flushes() {
        let mut merger = SubmitMergeHook::new();
        let merged = merger.merge_lists(&[(1, false), (2, true), (3, true), (4, false), (5, true)]);
        assert_eq!(merged, vec![1, 2, 4, 5]);
        assert_eq!(merger.merged_flushes(), 1);
    }

    #[test]
    fn quality_and_cheats_update_atomically() {
        let state = TitleQualityAndCheats::default();
        assert_eq!(state.rt_gi_preset(), RtGiPreset::Performance);
        state.set_rt_gi_preset(RtGiPreset::Ultra);
        assert_eq!(state.rt_gi_preset(), RtGiPreset::Ultra);
        state.set_lod_scale_pct(500);
        assert_eq!(state.lod_scale_pct(), 200);
        state.set_god_mode(true);
        assert!(state.god_mode());
        // 5.5: small_cull & vehicle_lod_bias
        assert_eq!(state.small_cull(), 1.0);
        assert_eq!(state.vehicle_lod_bias(), 0.0);
        state.set_small_cull(2.5);
        assert_eq!(state.small_cull(), 2.5);
        state.set_vehicle_lod_bias(-1.5);
        assert_eq!(state.vehicle_lod_bias(), -1.5);
        state.set_small_cull(999.0);
        assert_eq!(state.small_cull(), 16.0);
        state.set_vehicle_lod_bias(-99.0);
        assert_eq!(state.vehicle_lod_bias(), -8.0);
    }

    #[test]
    fn series_s_native_memory_budgets_patch_only_above_two_thirds_scale() {
        let mut image = vec![0u8; 64];
        image[8..12].copy_from_slice(&SERIES_S_RT_POOL_OLD_BYTES.to_le_bytes());
        image[32..36].copy_from_slice(&SERIES_S_PAGE_HEAP_OLD_PAGES.to_le_bytes());

        // At 720p (2/3 scale), should not patch.
        let noop = apply_series_s_native_memory_budgets(&mut image, 2.0 / 3.0, Some(8), Some(32));
        assert!(!noop.rt_pool_patched);
        assert!(!noop.page_heap_patched);

        // At 1080p (1.0 scale > 2/3), patches both sites.
        let patched = apply_series_s_native_memory_budgets(&mut image, 1.0, Some(8), Some(32));
        assert!(patched.rt_pool_patched);
        assert!(patched.page_heap_patched);
        assert_eq!(
            u32::from_le_bytes(image[8..12].try_into().unwrap()),
            SERIES_S_RT_POOL_NEW_BYTES
        );
        assert_eq!(
            u32::from_le_bytes(image[32..36].try_into().unwrap()),
            SERIES_S_PAGE_HEAP_NEW_PAGES
        );
    }

    #[test]
    fn title_submission_guard_wires_all_indirect_guard_helpers() {
        use crate::indirect_guard::{DispatchIndirectArgs, DrawIndirectArgs, GuardAction};
        let guard = global_submission_guard();
        let mut bad_dispatch = DispatchIndirectArgs {
            x: 1_000_000,
            y: 1,
            z: 1,
        };
        assert_eq!(
            guard.guard_dispatch(&mut bad_dispatch),
            GuardAction::ZeroedOutOfRange
        );
        let mut chain = [
            DispatchIndirectArgs { x: 8, y: 1, z: 1 },
            DispatchIndirectArgs {
                x: 999_999,
                y: 1,
                z: 1,
            },
        ];
        assert_eq!(guard.guard_split_dispatch_chain(&mut chain), 1);
        let mut bad_draw = DrawIndirectArgs {
            vertex_count: u32::MAX,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        };
        assert_eq!(
            guard.guard_draw(&mut bad_draw),
            GuardAction::ZeroedOutOfRange
        );
        assert_eq!(guard.sanitize_fence_flags(0xFFFF_FFFF), 0x7);
        assert_eq!(guard.sanitize_command_signature(false, false, 0xF), Ok(0));
        assert!(guard.sanitize_command_signature(true, false, 0).is_err());
        assert_eq!(guard.sanitize_resolve_query(0, 10, 8, 0, 32), Some((0, 4)));
        assert!(guard.sanitize_residency_priority(0) > 0);
    }
}
