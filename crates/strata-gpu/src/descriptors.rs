//! No-API Root Signatures, Descriptor Heaps, and Samplers.
//!
//! Translates D3D12.X root signatures, descriptor heaps (CBV/SRV/UAV, Sampler,
//! RTV, DSV), and sampler descriptors directly into Strata's 128-byte User SGPR
//! push-constant layout and Vulkan 1.3+ bindless / BDA tables.

use ash::vk;
use std::collections::HashMap;

/// Maximum User SGPR dwords packed into Strata's single global push-constant block (128 B).
pub const MAX_ROOT_DWORDS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootParamKind {
    Constants32Bit {
        num_values: u32,
        shader_register: u32,
    },
    Cbv {
        shader_register: u32,
    },
    Srv {
        shader_register: u32,
    },
    Uav {
        shader_register: u32,
    },
    DescriptorTable {
        range_count: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    Point,
    Linear,
    Anisotropic { max_anisotropy: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressMode {
    Wrap,
    Mirror,
    Clamp,
    Border,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDesc {
    pub filter: FilterMode,
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub address_w: AddressMode,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub compare_enable: bool,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            filter: FilterMode::Linear,
            address_u: AddressMode::Wrap,
            address_v: AddressMode::Wrap,
            address_w: AddressMode::Wrap,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 16.0,
            compare_enable: false,
        }
    }
}

impl SamplerDesc {
    /// Convert to a raw Vulkan `SamplerCreateInfo` for the No-API sampler table.
    pub fn to_vk_create_info(&self) -> vk::SamplerCreateInfo<'static> {
        let (min_f, mag_f, mip_f, aniso_en, max_aniso) = match self.filter {
            FilterMode::Point => (
                vk::Filter::NEAREST,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST,
                false,
                1.0,
            ),
            FilterMode::Linear => (
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR,
                false,
                1.0,
            ),
            FilterMode::Anisotropic { max_anisotropy } => (
                vk::Filter::LINEAR,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR,
                true,
                max_anisotropy.min(max_anisotropy_cap()).clamp(1, 16) as f32,
            ),
        };
        let addr = |m: AddressMode| match m {
            AddressMode::Wrap => vk::SamplerAddressMode::REPEAT,
            AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
            AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            AddressMode::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        };
        // Sanitize NaN/Inf/negative LODs & bias.
        let min_lod = if self.min_lod.is_finite() {
            self.min_lod.max(0.0)
        } else {
            0.0
        };
        let max_lod = if self.max_lod.is_finite() {
            self.max_lod.max(min_lod)
        } else {
            vk::LOD_CLAMP_NONE.max(min_lod)
        };
        let raw_bias = if self.mip_lod_bias.is_finite() {
            self.mip_lod_bias.clamp(-16.0, 15.99)
        } else {
            0.0
        };
        let is_plain_material = max_lod > min_lod && !self.compare_enable;
        let mut eff_aniso_en = aniso_en;
        let mut eff_max_aniso = max_aniso;
        let mut eff_mip_bias = raw_bias;
        if is_plain_material {
            if let Some(floor) = min_anisotropy_floor() {
                eff_aniso_en = true;
                eff_max_aniso = eff_max_aniso.max(floor).min(max_anisotropy_cap() as f32);
            }
            if let Some(bias) = material_mip_lod_bias() {
                eff_mip_bias = bias;
            }
        }
        vk::SamplerCreateInfo::default()
            .mag_filter(mag_f)
            .min_filter(min_f)
            .mipmap_mode(mip_f)
            .address_mode_u(addr(self.address_u))
            .address_mode_v(addr(self.address_v))
            .address_mode_w(addr(self.address_w))
            .mip_lod_bias(eff_mip_bias)
            .anisotropy_enable(eff_aniso_en)
            .max_anisotropy(eff_max_aniso)
            .compare_enable(self.compare_enable)
            .compare_op(vk::CompareOp::LESS_OR_EQUAL)
            .min_lod(min_lod)
            .max_lod(max_lod)
    }
}

/// Clamps float sampler border color channels to finite `[0.0, 1.0]`.
#[inline]
pub fn sanitize_float_border_color(color: [f32; 4]) -> [f32; 4] {
    color.map(|c| {
        if c.is_finite() {
            c.clamp(0.0, 1.0)
        } else {
            0.0
        }
    })
}

/// Dynamic anisotropic filtering cap (`STRATA_MAX_ANISO`, clamped `1..=16`).
pub fn max_anisotropy_cap() -> u32 {
    crate::envx::var("STRATA_MAX_ANISO")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .map_or(16, |v| v.clamp(1, 16))
}

/// Opt-in minimum anisotropy floor (`STRATA_MIN_ANISO`, clamped `2..=16`)
/// applied strictly to plain multi-mip material samplers.
pub fn min_anisotropy_floor() -> Option<f32> {
    crate::envx::var("STRATA_MIN_ANISO")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .map(|v| v.clamp(2, 16) as f32)
}

/// Opt-in mip LOD bias (`STRATA_MIP_LOD_BIAS`, clamped `-3.0..=3.0`)
/// applied strictly to plain multi-mip material samplers.
pub fn material_mip_lod_bias() -> Option<f32> {
    crate::envx::var("STRATA_MIP_LOD_BIAS")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(-3.0, 3.0))
}

/// Root signature mapping D3D12 root parameters onto contiguous User SGPR slots.
#[derive(Debug, Clone)]
pub struct RootSignature {
    pub id: u64,
    pub params: Vec<RootParamKind>,
    pub param_sgpr_offsets: Vec<usize>,
    pub total_dwords: usize,
    pub static_samplers: Vec<SamplerDesc>,
}

impl RootSignature {
    pub fn build(id: u64, params: Vec<RootParamKind>, static_samplers: Vec<SamplerDesc>) -> Self {
        let mut offsets = Vec::with_capacity(params.len());
        let mut cursor = 0usize;
        for &p in &params {
            offsets.push(cursor);
            let width = match p {
                RootParamKind::Constants32Bit { num_values, .. } => num_values as usize,
                RootParamKind::Cbv { .. }
                | RootParamKind::Srv { .. }
                | RootParamKind::Uav { .. } => 2, // 64-bit BDA
                RootParamKind::DescriptorTable { .. } => 2, // 64-bit table base address
            };
            cursor = (cursor + width).min(MAX_ROOT_DWORDS);
        }
        let mut static_samplers = static_samplers;
        // Canonicalize static sampler order across runs for deterministic VkPipelineCache hits.
        static_samplers.sort_by(|a, b| {
            let filter_key = |f: FilterMode| match f {
                FilterMode::Point => (0u8, 0u32),
                FilterMode::Linear => (1u8, 0u32),
                FilterMode::Anisotropic { max_anisotropy: n } => (2u8, n),
            };
            (
                filter_key(a.filter),
                a.address_u as u8,
                a.address_v as u8,
                a.address_w as u8,
                a.compare_enable,
                a.mip_lod_bias.to_bits(),
                a.min_lod.to_bits(),
                a.max_lod.to_bits(),
            )
                .cmp(&(
                    filter_key(b.filter),
                    b.address_u as u8,
                    b.address_v as u8,
                    b.address_w as u8,
                    b.compare_enable,
                    b.mip_lod_bias.to_bits(),
                    b.min_lod.to_bits(),
                    b.max_lod.to_bits(),
                ))
        });
        Self {
            id,
            params,
            param_sgpr_offsets: offsets,
            total_dwords: cursor,
            static_samplers,
        }
    }

    /// Pack a 64-bit BDA pointer or descriptor table base into the User SGPR push-constant array.
    pub fn write_u64_param(
        &self,
        param_index: usize,
        value: u64,
        user_sgprs: &mut [u32; MAX_ROOT_DWORDS],
    ) {
        if let Some(&off) = self.param_sgpr_offsets.get(param_index)
            && off + 1 < MAX_ROOT_DWORDS
        {
            user_sgprs[off] = value as u32;
            user_sgprs[off + 1] = (value >> 32) as u32;
        }
    }
}

/// Descriptor heap type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorHeapKind {
    CbvSrvUav,
    Sampler,
    Rtv,
    Dsv,
}

/// One stored descriptor slot (32 bytes = 8 dwords, matching RDNA2 T#/V#/S# descriptors).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RawDescriptor {
    pub words: [u32; 8],
}

impl RawDescriptor {
    /// Zeroes unused ABI padding / inactive SRV/UAV union tail words before
    /// hashing or caching, preventing unbounded cache growth from uninitialized
    /// stack/heap padding.
    pub fn normalize(&mut self, active_dwords: usize) {
        let keep = active_dwords.min(8);
        for w in &mut self.words[keep..] {
            *w = 0;
        }
    }

    pub fn normalized(mut self, active_dwords: usize) -> Self {
        self.normalize(active_dwords);
        self
    }
}

/// Unaligned raw/CBV buffer view descriptor preserving exact byte offsets via BDA
/// (never dropping unaligned views to null), with a 64 KiB-aligned shadow helper
/// for paths requiring UBO alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnalignedBufferView {
    pub gpu_va: u64,
    pub byte_offset: u64,
    pub byte_size: u64,
    pub min_lod_clamp_bits: u32,
}

impl UnalignedBufferView {
    pub fn effective_bda(&self) -> u64 {
        self.gpu_va.wrapping_add(self.byte_offset)
    }

    /// Returns `(aligned_base, sub_offset)` aligned down to 64 KiB for UBO shadow copies.
    pub fn aligned_64k(&self) -> (u64, u32) {
        let ea = self.effective_bda();
        let base = ea & !0xFFFF;
        (base, (ea - base) as u32)
    }
}

/// Default capacity for capped dynamic descriptor heaps (393,216 slots).
pub const DEFAULT_DYNAMIC_HEAP_SLOTS: usize = 393_216;

/// Plain next-fit scan allocator for dynamic descriptor heaps (default 393,216 slots).
#[derive(Debug, Clone)]
pub struct DynamicDescriptorAllocator {
    occupied: Vec<bool>,
    cursor: usize,
    allocated: usize,
}

impl Default for DynamicDescriptorAllocator {
    fn default() -> Self {
        Self::new(DEFAULT_DYNAMIC_HEAP_SLOTS)
    }
}

impl DynamicDescriptorAllocator {
    pub fn new(capacity: usize) -> Self {
        Self {
            occupied: vec![false; capacity],
            cursor: 0,
            allocated: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.occupied.len()
    }

    pub fn allocated_count(&self) -> usize {
        self.allocated
    }

    /// Plain next-fit scan with wrap-around.
    pub fn allocate(&mut self) -> Option<usize> {
        let cap = self.occupied.len();
        if cap == 0 || self.allocated >= cap {
            return None;
        }
        for step in 0..cap {
            let idx = (self.cursor + step) % cap;
            if !self.occupied[idx] {
                self.occupied[idx] = true;
                self.cursor = (idx + 1) % cap;
                self.allocated += 1;
                return Some(idx);
            }
        }
        None
    }

    pub fn free(&mut self, slot: usize) -> bool {
        if let Some(occ) = self.occupied.get_mut(slot)
            && *occ
        {
            *occ = false;
            self.allocated -= 1;
            return true;
        }
        false
    }
}

/// 2-level 64-bit bitmap dynamic slot allocator with batched `release_many` (Item 30).
#[derive(Debug)]
pub struct DynamicSlots {
    l1: Vec<u64>, // bit = 1 means corresponding l2 word has >= 1 free slot
    l2: Vec<u64>, // bit = 1 means slot is FREE
    capacity: usize,
    allocated: usize,
}

impl DynamicSlots {
    pub fn new(capacity: usize) -> Self {
        let l2_words = capacity.div_ceil(64).max(1);
        let l1_words = l2_words.div_ceil(64).max(1);
        let mut l2 = vec![u64::MAX; l2_words];
        let rem = capacity % 64;
        if rem != 0 {
            l2[l2_words - 1] = (1u64 << rem) - 1;
        }
        let mut l1 = vec![0u64; l1_words];
        for i in 0..l2_words {
            if l2[i] != 0 {
                l1[i / 64] |= 1u64 << (i % 64);
            }
        }
        Self {
            l1,
            l2,
            capacity,
            allocated: 0,
        }
    }

    pub fn alloc(&mut self) -> Option<u32> {
        for (i1, &w1) in self.l1.iter().enumerate() {
            if w1 == 0 {
                continue;
            }
            let b1 = w1.trailing_zeros() as usize;
            let idx2 = i1 * 64 + b1;
            let w2 = self.l2[idx2];
            let b2 = w2.trailing_zeros() as usize;
            let slot = idx2 * 64 + b2;
            if slot >= self.capacity {
                return None;
            }
            self.l2[idx2] &= !(1u64 << b2);
            if self.l2[idx2] == 0 {
                self.l1[i1] &= !(1u64 << b1);
            }
            self.allocated += 1;
            return Some(slot as u32);
        }
        None
    }

    pub fn release_many(&mut self, slots: &[u32]) -> usize {
        let mut freed = 0usize;
        for &s in slots {
            let slot = s as usize;
            if slot >= self.capacity {
                continue;
            }
            let idx2 = slot / 64;
            let b2 = slot % 64;
            let mask = 1u64 << b2;
            if (self.l2[idx2] & mask) == 0 {
                self.l2[idx2] |= mask;
                self.l1[idx2 / 64] |= 1u64 << (idx2 % 64);
                self.allocated = self.allocated.saturating_sub(1);
                freed += 1;
            }
        }
        freed
    }

    pub fn allocated(&self) -> usize {
        self.allocated
    }

    /// Collects free slot indices within `[start, start + count)` so callers
    /// can asynchronously unpin idle dynamic slots in [`DescriptorKeepRefTable`].
    pub fn collect_free_slots_in(&self, start: usize, count: usize) -> Vec<u32> {
        let end = start.saturating_add(count).min(self.capacity);
        let mut free = Vec::new();
        for slot in start..end {
            let idx2 = slot / 64;
            let b2 = slot % 64;
            if (self.l2[idx2] & (1u64 << b2)) != 0 {
                free.push(slot as u32);
            }
        }
        free
    }

    /// Phase 1 of two-phase lock-free-retire batch release: filters `slots` to
    /// currently-occupied valid slots while keeping them marked allocated so
    /// concurrent threads cannot reuse them while retained resources unpin.
    pub fn take_allocated_slots(&self, slots: &[u32]) -> Vec<u32> {
        let mut taken = Vec::with_capacity(slots.len());
        for &s in slots {
            let slot = s as usize;
            if slot >= self.capacity {
                continue;
            }
            let idx2 = slot / 64;
            let b2 = slot % 64;
            if (self.l2[idx2] & (1u64 << b2)) == 0 {
                taken.push(s);
            }
        }
        taken
    }

    /// Phase 3 of two-phase lock-free-retire batch release: marks `slots` free
    /// after their retained resources have been unpinned outside the slot lock.
    pub fn finish_release_slots(&mut self, slots: &[u32]) -> usize {
        self.release_many(slots)
    }
}

/// Coordinates a two-phase lock-free-retire dynamic descriptor batch release:
/// 1. Short `slots_lock` hold to record currently-occupied slots (leaving them marked taken).
/// 2. Unpin retained resources under `keep_refs` with `slots_lock` released.
/// 3. Short `slots_lock` hold to mark those slots free.
///
/// Returns `(unpinned_refs, freed_slots)`.
pub fn release_slots_two_phase(
    slots_lock: &std::sync::Mutex<DynamicSlots>,
    keep_refs: &std::sync::Mutex<DescriptorKeepRefTable>,
    slots: &[u32],
) -> (usize, usize) {
    let taken = {
        let guard = slots_lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.take_allocated_slots(slots)
    };
    if taken.is_empty() {
        return (0, 0);
    }
    let unpinned = {
        let mut guard = keep_refs.lock().unwrap_or_else(|e| e.into_inner());
        guard.unpin_slots(&taken)
    };
    let freed = {
        let mut guard = slots_lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.finish_release_slots(&taken)
    };
    (unpinned, freed)
}

/// Integer vs. float sampler border color tagging & 4,000-slot custom border cache (Item 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BorderColorKey {
    pub rgba_bits: [u32; 4],
    pub is_integer: bool,
}

#[derive(Debug, Default)]
pub struct CustomBorderColorCache {
    entries: std::collections::HashMap<BorderColorKey, u32>,
}

impl CustomBorderColorCache {
    pub const MAX_CUSTOM_BORDERS: usize = 4_000;

    pub fn get_or_insert(&mut self, key: BorderColorKey) -> Option<u32> {
        if let Some(&id) = self.entries.get(&key) {
            return Some(id);
        }
        if self.entries.len() >= Self::MAX_CUSTOM_BORDERS {
            return None;
        }
        let id = self.entries.len() as u32;
        self.entries.insert(key, id);
        Some(id)
    }
}

/// Virtual descriptor heap exposing contiguous CPU and GPU virtual addresses.
#[derive(Debug, Clone)]
pub struct DescriptorHeap {
    pub id: u64,
    pub kind: DescriptorHeapKind,
    pub base_va: u64,
    pub stride: u64,
    pub slots: Vec<RawDescriptor>,
    /// Count of stray sampler records nulled out when written to a view heap.
    stray_sampler_nulls: u64,
}

impl DescriptorHeap {
    pub fn new(id: u64, kind: DescriptorHeapKind, base_va: u64, capacity: usize) -> Self {
        Self {
            id,
            kind,
            base_va,
            stride: 32,
            slots: vec![RawDescriptor::default(); capacity],
            stray_sampler_nulls: 0,
        }
    }

    /// Number of stray sampler records nulled instead of corrupting a view heap.
    pub fn stray_sampler_nulls(&self) -> u64 {
        self.stray_sampler_nulls
    }

    /// Writes a descriptor slot into a view heap, substituting a null view if a stray
    /// sampler record arrives in a `CbvSrvUav` heap.
    pub fn write_view_checked(
        &mut self,
        index: usize,
        desc: RawDescriptor,
        is_sampler_record: bool,
    ) -> bool {
        if self.kind == DescriptorHeapKind::CbvSrvUav && is_sampler_record {
            if let Some(slot) = self.slots.get_mut(index) {
                *slot = RawDescriptor::default();
                self.stray_sampler_nulls = self.stray_sampler_nulls.saturating_add(1);
                return true;
            }
            return false;
        }
        self.write(index, desc)
    }

    pub fn byte_len(&self) -> u64 {
        (self.slots.len() as u64).saturating_mul(self.stride)
    }

    pub fn contains_va_range(&self, at: u64, len: u64) -> bool {
        in_shader_heap(self.base_va, self.byte_len(), at, len)
    }

    pub fn handle_at(&self, index: usize) -> Option<u64> {
        (index < self.slots.len()).then_some(self.base_va + (index as u64) * self.stride)
    }

    pub fn index_of(&self, handle: u64) -> Option<usize> {
        if !in_shader_heap(self.base_va, self.byte_len(), handle, self.stride) {
            return None;
        }
        let off = handle.checked_sub(self.base_va)?;
        if !off.is_multiple_of(self.stride) {
            return None;
        }
        let idx = (off / self.stride) as usize;
        (idx < self.slots.len()).then_some(idx)
    }

    pub fn write(&mut self, index: usize, desc: RawDescriptor) -> bool {
        let Some(handle) = self.handle_at(index) else {
            return false;
        };
        if !in_shader_heap(self.base_va, self.byte_len(), handle, self.stride) {
            return false;
        }
        let active_dwords = match self.kind {
            DescriptorHeapKind::Sampler | DescriptorHeapKind::Rtv | DescriptorHeapKind::Dsv => 4,
            DescriptorHeapKind::CbvSrvUav => {
                if desc.words[0..4] == [0; 4] {
                    4
                } else {
                    8
                }
            }
        };
        self.write_normalized(index, desc, active_dwords)
    }

    /// Writes a descriptor slot after zeroing unused ABI padding words beyond `active_dwords`.
    pub fn write_normalized(
        &mut self,
        index: usize,
        mut desc: RawDescriptor,
        active_dwords: usize,
    ) -> bool {
        if placed_normal_enabled()
            && self.kind == DescriptorHeapKind::CbvSrvUav
            && active_dwords < 8
        {
            normalize_placed_view_words(&mut desc.words, false, active_dwords.saturating_sub(3));
        }
        if let Some(slot) = self.slots.get_mut(index) {
            *slot = desc.normalized(active_dwords);
            true
        } else {
            false
        }
    }

    /// Writes a placed SRV/UAV view descriptor into `index`, applying
    /// [`normalize_placed_view_words`] when `STRATA_PLACED_NORMAL` is enabled
    /// so uninitialized guest stack padding cannot cause unbounded view-cache growth.
    pub fn write_placed_view(
        &mut self,
        index: usize,
        mut desc: RawDescriptor,
        is_srv: bool,
        active_union_words: usize,
    ) -> bool {
        if placed_normal_enabled() {
            normalize_placed_view_words(&mut desc.words, is_srv, active_union_words);
        }
        if let Some(slot) = self.slots.get_mut(index) {
            *slot = desc;
            true
        } else {
            false
        }
    }

    /// Decodes a V# buffer descriptor slot into an [`UnalignedBufferView`]
    /// preserving exact byte offsets via BDA.
    pub fn read_unaligned_buffer_view(&self, index: usize) -> Option<UnalignedBufferView> {
        let desc = self.read(index)?;
        let base_lo = u64::from(desc.words[0]);
        let base_hi = u64::from(desc.words[1] & 0xFFFF);
        let gpu_va = base_lo | (base_hi << 32);
        let byte_size = u64::from(desc.words[2]);
        if gpu_va == 0 || byte_size == 0 {
            return None;
        }
        Some(UnalignedBufferView {
            gpu_va,
            byte_offset: 0,
            byte_size,
            min_lod_clamp_bits: 0,
        })
    }

    pub fn read(&self, index: usize) -> Option<RawDescriptor> {
        self.slots.get(index).copied()
    }
}

/// Registry of active descriptor heaps, root signatures, and sampler descriptors.
#[derive(Debug, Default)]
pub struct DescriptorState {
    next_id: u64,
    next_va: u64,
    pub root_signatures: HashMap<u64, RootSignature>,
    pub heaps: HashMap<u64, DescriptorHeap>,
    pub samplers: std::collections::BTreeMap<u64, SamplerDesc>,
    /// 393,216-slot dynamic descriptor allocator.
    pub dynamic_alloc: DynamicDescriptorAllocator,
    /// Resources currently bound for in-place UAV/RT updates (`set_inplace_active`).
    pub inplace_active: std::collections::HashSet<u64>,
    /// Raw Twins liveness map: resource VA -> live twin handle/epoch.
    pub raw_twins: HashMap<u64, u64>,
    /// Placed-filler twins map: base VA -> filler twin VA.
    pub placed_filler_twins: HashMap<u64, u64>,
    /// Deferred bindless CBV updates `(heap_id, slot_index, gpu_va, size_bytes)`.
    pub deferred_bindless_cbvs: Vec<(u64, usize, u64, u32)>,
    /// Preserved unknown view formats keyed by `(heap_id, slot_index)`.
    pub unknown_view_formats: HashMap<(u64, usize), u32>,
    /// Deferred descriptor overwrites gated by active-list sequence barriers.
    pub deferred_writer: DeferredDescriptorWriter,
    /// Batch dynamic descriptor table releaser (`STRATA_BATCH_FREE=1`).
    pub batch_releaser: BatchDescriptorReleaser,
    /// Indexed heap buffer spans for heap sync at submit (`STRATA_HEAP_SYNC_AT_SUBMIT=1`).
    pub heap_spans: crate::heap_marks::HeapSpanIndex,
    /// Renderer port #2/#5/#7/RT descriptor router.
    pub port_router: crate::port_descriptors::PortDescriptorRouter,
    /// Title descriptor-copy / heap-write site hook table.
    pub heap_hooks: crate::heap_hooks::HeapWriteHookTable,
    /// Texture GPU VAs released by the title whose stale descriptor slots
    /// should be nulled so VRAM is not pinned across resolution/respawn resets.
    pub released_textures: Vec<u64>,
}

impl DescriptorState {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            next_va: 0x0001_0000_0000,
            dynamic_alloc: DynamicDescriptorAllocator::default(),
            ..Default::default()
        }
    }

    /// Allocates a slot from the 393,216-slot dynamic descriptor allocator.
    pub fn alloc_dynamic_slot(&mut self) -> Option<usize> {
        self.dynamic_alloc.allocate()
    }

    /// Write or defer a descriptor slot overwrite guarded by active-list sequence barriers.
    pub fn write_or_defer_slot(
        &mut self,
        slot_index: u32,
        kind: SlotKind,
        resource_va: u64,
    ) -> bool {
        self.deferred_writer
            .write_or_defer(slot_index, kind, resource_va)
    }

    /// Flush all deferred descriptor writes whose active-list sequence barrier
    /// has been reached (`active_list_seq <= completed_seq`).
    pub fn flush_deferred_writes(&mut self, completed_seq: u64) -> usize {
        self.deferred_writer.flush_deferred_writes(completed_seq)
    }

    /// Queue a dynamic descriptor table for batched release.
    pub fn queue_batch_release(&mut self, table_id: u32) {
        self.batch_releaser.queue_release(table_id);
    }

    /// Reclaim all batched dynamic descriptor table releases, returning their
    /// slots to `dynamic_alloc`.
    pub fn reclaim_batch_releases(&mut self) -> usize {
        let freed = self.batch_releaser.flush_releases();
        let count = freed.len();
        for slot in freed {
            self.dynamic_alloc.free(slot as usize);
        }
        count
    }

    /// Clamp a root CBV descriptor table entry to hardware bounds.
    pub fn clamp_root_cbv(gpu_va: u64, size_bytes: u32) -> ClampedRootCbv {
        ClampedRootCbv::clamp(gpu_va, size_bytes)
    }

    /// Drain dirty indexed heap buffer spans at command-list submit time.
    pub fn sync_heap_spans_at_submit(&mut self) -> Vec<(u32, u32)> {
        self.heap_spans.sync_at_submit()
    }

    /// Resolves an unaligned raw/CBV buffer view and returns `(view, shadow_copy_bytes)`
    /// capped at 64 KiB for UBO shadow copies.
    pub fn resolve_unaligned_ubo_shadow(
        &self,
        heap_id: u64,
        index: usize,
    ) -> Option<(UnalignedBufferView, usize)> {
        let view = self
            .heaps
            .get(&heap_id)?
            .read_unaligned_buffer_view(index)?;
        let copy_bytes = (view.byte_size as usize).min(64 * 1024);
        Some((view, copy_bytes))
    }

    /// Marks whether a resource VA is actively used in-place (`set_inplace_active`).
    pub fn set_inplace_active(&mut self, resource_va: u64, active: bool) {
        if active {
            self.inplace_active.insert(resource_va);
        } else {
            self.inplace_active.remove(&resource_va);
        }
    }

    /// Returns `true` if `resource_va` is currently bound in-place and must not be evicted.
    pub fn is_inplace_active(&self, resource_va: u64) -> bool {
        self.inplace_active.contains(&resource_va)
    }

    /// Cold-eviction guard (`live_inplace_slots`): returns `false` if the resource
    /// is actively used in-place.
    pub fn can_evict_cold(&self, resource_va: u64) -> bool {
        !self.inplace_active.contains(&resource_va)
    }

    /// Registers or refreshes a Raw Twin / immediate depth-twin liveness entry.
    pub fn register_raw_twin(&mut self, resource_va: u64, epoch: u64) {
        self.raw_twins.insert(resource_va, epoch);
    }

    /// Returns `true` if a Raw Twin is live for `resource_va`.
    pub fn is_raw_twin_live(&self, resource_va: u64) -> bool {
        self.raw_twins.contains_key(&resource_va)
    }

    /// Registers a placed-filler twin for overlapping placed resources.
    pub fn register_placed_filler_twin(&mut self, base_va: u64, filler_va: u64) {
        self.placed_filler_twins.insert(base_va, filler_va);
    }

    /// Queues a deferred bindless CBV update to be materialized on submit.
    pub fn defer_bindless_cbv(&mut self, heap_id: u64, slot: usize, gpu_va: u64, size_bytes: u32) {
        self.deferred_bindless_cbvs
            .push((heap_id, slot, gpu_va, size_bytes));
    }

    /// Preserves an unknown DXGI view format on a descriptor slot.
    pub fn preserve_unknown_view_format(&mut self, heap_id: u64, slot: usize, dxgi_format: u32) {
        self.unknown_view_formats
            .insert((heap_id, slot), dxgi_format);
    }

    /// Clamps `ResourceMinLODClamp` against the texture's mip count.
    pub fn clamp_resource_min_lod(min_lod_clamp: f32, mip_levels: u32) -> f32 {
        if min_lod_clamp.is_nan() {
            return 0.0;
        }
        let max_lod = mip_levels.saturating_sub(1) as f32;
        min_lod_clamp.clamp(0.0, max_lod)
    }

    /// Returns `true` when `slot` is in `half_views` and should bind as `R16_UINT`.
    pub fn is_half_view_slot(slot: u32, half_views: &[u32]) -> bool {
        half_views.binary_search(&slot).is_ok()
    }

    pub fn create_root_signature(
        &mut self,
        params: Vec<RootParamKind>,
        static_samplers: Vec<SamplerDesc>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.root_signatures
            .insert(id, RootSignature::build(id, params, static_samplers));
        id
    }

    pub fn create_heap(&mut self, kind: DescriptorHeapKind, capacity: usize) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let va = self.next_va;
        self.next_va += ((capacity.max(1) as u64) * 32).next_multiple_of(65536);
        self.heaps
            .insert(id, DescriptorHeap::new(id, kind, va, capacity));
        id
    }

    /// Destroys a descriptor heap and evicts its per-heap deferred/format caches
    /// so destroyed heaps cannot pin buffers or collide on address/ID reuse.
    pub fn destroy_heap(&mut self, heap_id: u64) -> bool {
        let existed = self.heaps.remove(&heap_id).is_some();
        self.deferred_bindless_cbvs
            .retain(|&(id, _, _, _)| id != heap_id);
        self.unknown_view_formats
            .retain(|&(id, _), _| id != heap_id);
        existed
    }

    /// Records a released texture GPU VA so stale descriptor slots pointing to it
    /// can be nulled by [`Self::null_released_texture_slots`].
    pub fn mark_texture_released(&mut self, gpu_va: u64) {
        if gpu_va != 0 {
            self.released_textures.push(gpu_va);
        }
    }

    /// Scans shader-visible CBV/SRV/UAV heaps and nulls any descriptor slot whose
    /// encoded 48-bit base address matches a released texture VA, then drains
    /// `released_textures`. Returns the number of nulled slots.
    pub fn null_released_texture_slots(&mut self) -> usize {
        if self.released_textures.is_empty() {
            return 0;
        }
        let released: std::collections::HashSet<u64> = self.released_textures.drain(..).collect();
        let mut nulled = 0usize;
        for heap in self.heaps.values_mut() {
            if heap.kind != DescriptorHeapKind::CbvSrvUav {
                continue;
            }
            for slot in &mut heap.slots {
                let va = u64::from(slot.words[0]) | (u64::from(slot.words[1] & 0xFFFF) << 32);
                if va != 0 && released.contains(&va) {
                    *slot = RawDescriptor::default();
                    nulled += 1;
                }
            }
        }
        nulled
    }

    pub fn create_sampler(&mut self, desc: SamplerDesc) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.samplers.insert(id, desc);
        id
    }

    /// Canonicalizes a placed `(resource_desc, view_desc)` word pair for
    /// view-shape deduplication when `STRATA_PLACED_NORMAL` is enabled.
    pub fn canonical_placed_key(
        mut resource_words: [u32; 16],
        mut view_words: [u32; 8],
        is_srv: bool,
        active_union_words: usize,
    ) -> ([u32; 16], [u32; 8]) {
        if placed_normal_enabled() {
            normalize_placed_resource_words(&mut resource_words);
            normalize_placed_view_words(&mut view_words, is_srv, active_union_words);
        }
        (resource_words, view_words)
    }

    /// Writes a placed SRV/UAV descriptor at a shader-visible heap GPU VA `handle`.
    /// Normalizes both `resource_words` and `view_words` (when `STRATA_PLACED_NORMAL`
    /// is enabled) and validates `[handle, handle + stride)` against `in_shader_heap`.
    /// Returns `Some((heap_id, slot_index))` on success, or `None` if `handle` does
    /// not fall inside any shader-visible heap.
    pub fn create_placed_view_descriptor(
        &mut self,
        handle: u64,
        resource_words: &mut [u32; 16],
        view_words: &mut [u32; 8],
        is_srv: bool,
        active_union_words: usize,
    ) -> Option<(u64, usize)> {
        if placed_normal_enabled() {
            normalize_placed_resource_words(resource_words);
            normalize_placed_view_words(view_words, is_srv, active_union_words);
        }
        let target = self.heaps.iter().find_map(|(&heap_id, heap)| {
            if in_shader_heap(heap.base_va, heap.byte_len(), handle, heap.stride) {
                heap.index_of(handle).map(|slot| (heap_id, slot))
            } else {
                None
            }
        })?;
        let (heap_id, slot_idx) = target;
        let heap = self.heaps.get_mut(&heap_id)?;
        let desc = RawDescriptor { words: *view_words };
        heap.write_placed_view(slot_idx, desc, is_srv, active_union_words)
            .then_some((heap_id, slot_idx))
    }

    /// Copy descriptors between heaps (`CopyDescriptorsSimple`).
    pub fn copy_descriptors(
        &mut self,
        src_heap: u64,
        src_idx: usize,
        dst_heap: u64,
        dst_idx: usize,
        count: usize,
    ) -> usize {
        if count == 0 {
            return 0;
        }
        let Some(src_slice) = self
            .heaps
            .get(&src_heap)
            .and_then(|h| {
                let src_va = h.handle_at(src_idx)?;
                let span = (count as u64).checked_mul(h.stride)?;
                if !in_shader_heap(h.base_va, h.byte_len(), src_va, span) {
                    return None;
                }
                h.slots.get(src_idx..src_idx + count)
            })
            .map(|s| s.to_vec())
        else {
            return 0;
        };
        let Some(dst) = self.heaps.get_mut(&dst_heap) else {
            return 0;
        };
        let Some(dst_va) = dst.handle_at(dst_idx) else {
            return 0;
        };
        let Some(dst_span) = (count as u64).checked_mul(dst.stride) else {
            return 0;
        };
        if !in_shader_heap(dst.base_va, dst.byte_len(), dst_va, dst_span) {
            return 0;
        }
        let mut copied = 0;
        for (i, desc) in src_slice.into_iter().enumerate() {
            if dst.write(dst_idx + i, desc) {
                copied += 1;
            }
        }
        copied
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_signature_and_descriptor_heaps_pack_and_copy() {
        let mut ds = DescriptorState::new();
        let rs_id = ds.create_root_signature(
            vec![
                RootParamKind::Constants32Bit {
                    num_values: 4,
                    shader_register: 0,
                },
                RootParamKind::Cbv { shader_register: 1 },
            ],
            vec![SamplerDesc::default()],
        );
        let mut sgprs = [0u32; MAX_ROOT_DWORDS];
        ds.root_signatures[&rs_id].write_u64_param(1, 0xDEAD_BEEF_1234_5678, &mut sgprs);
        assert_eq!(sgprs[4], 0x1234_5678);
        assert_eq!(sgprs[5], 0xDEAD_BEEF);

        let h1 = ds.create_heap(DescriptorHeapKind::CbvSrvUav, 64);
        let h2 = ds.create_heap(DescriptorHeapKind::CbvSrvUav, 64);
        let raw = RawDescriptor {
            words: [1, 2, 3, 4, 5, 6, 7, 8],
        };
        ds.heaps.get_mut(&h1).unwrap().write(3, raw);
        assert_eq!(ds.copy_descriptors(h1, 3, h2, 10, 1), 1);
        assert_eq!(ds.heaps[&h2].read(10), Some(raw));
    }

    #[test]
    fn sampler_write_normalizes_padding_and_allocator_wraps_393k() {
        let mut heap = DescriptorHeap::new(1, DescriptorHeapKind::Sampler, 0x1000, 8);
        let dirty = RawDescriptor {
            words: [1, 2, 3, 4, 0xDEAD, 0xBEEF, 0xCAFE, 0xBABE],
        };
        assert!(heap.write(0, dirty));
        assert_eq!(heap.read(0).unwrap().words, [1, 2, 3, 4, 0, 0, 0, 0]);

        let default_alloc = DynamicDescriptorAllocator::default();
        assert_eq!(default_alloc.capacity(), DEFAULT_DYNAMIC_HEAP_SLOTS);
        assert_eq!(DEFAULT_DYNAMIC_HEAP_SLOTS, 393_216);

        let mut alloc = DynamicDescriptorAllocator::new(3);
        assert_eq!(alloc.allocate(), Some(0));
        assert_eq!(alloc.allocate(), Some(1));
        assert_eq!(alloc.allocate(), Some(2));
        assert_eq!(alloc.allocate(), None);
        assert!(alloc.free(1));
        assert_eq!(alloc.allocate(), Some(1));
    }

    #[test]
    fn lock_free_descriptor_cache_raw_twin_and_deferred_retire() {
        let cache = LockFreeDescriptorCache::new(16);
        assert_eq!(cache.fast_path_lookup(3), None);
        cache.publish(3, 0xCAFE_BABE);
        assert_eq!(cache.fast_path_lookup(3), Some(0xCAFE_BABE));
        cache.invalidate(3);
        assert_eq!(cache.fast_path_lookup(3), None);

        // Relocate unaligned twin view (fixes AMD tree flicker).
        assert_eq!(relocate_unaligned_twin_view(0x1004, 256), 0x1100);
        assert_eq!(relocate_unaligned_twin_view(0x1200, 256), 0x1200);

        // Zero-refcount deferred retire waits 3 frames before releasing.
        let mut retirer = DeferredSlotRetirer::default();
        retirer.retire_resource(42, 10);
        assert!(retirer.collect_ready(12).is_empty());
        assert_eq!(retirer.collect_ready(13), vec![42]);
    }

    #[test]
    fn static_sampler_order_log_persists_deterministic_order() {
        let path = std::env::temp_dir().join("strata_static_samplers_test.txt");
        let _ = std::fs::remove_file(&path);
        let mut log = StaticSamplerOrderLog::default();
        assert_eq!(log.index_or_insert(0xAAA), 0);
        assert_eq!(log.index_or_insert(0xBBB), 1);
        assert_eq!(log.index_or_insert(0xAAA), 0);
        log.save(&path).unwrap();

        let loaded = StaticSamplerOrderLog::load(&path);
        assert_eq!(loaded.ordered_hashes(), &[0xAAA, 0xBBB]);
        let _ = std::fs::remove_file(&path);
    }
}

// ============================================================================
// G8: Lock-Free Descriptor Fast-Path, Raw-Twin Copy & Zero-Refcount Deferred Retire
// ============================================================================

/// Lock-free atomic descriptor slot cache allowing readers to hit already-populated
/// descriptor slots without acquiring a heap mutex.
#[derive(Debug)]
pub struct LockFreeDescriptorCache {
    slots: Vec<std::sync::atomic::AtomicU64>,
}

impl LockFreeDescriptorCache {
    pub fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(std::sync::atomic::AtomicU64::new(0));
        }
        Self { slots }
    }

    /// Lock-free fast-path lookup for `slot`. Returns `Some(handle)` if populated.
    #[inline]
    pub fn fast_path_lookup(&self, slot: usize) -> Option<u64> {
        let v = self
            .slots
            .get(slot)?
            .load(std::sync::atomic::Ordering::Acquire);
        (v != 0).then_some(v)
    }

    #[inline]
    pub fn publish(&self, slot: usize, handle: u64) {
        if let Some(atom) = self.slots.get(slot) {
            atom.store(handle, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    pub fn invalidate(&self, slot: usize) {
        if let Some(atom) = self.slots.get(slot) {
            atom.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Aligns an unaligned raw-twin buffer view address up to `alignment` (typically
/// 64 or 256 bytes), preventing AMD RDNA2/3 foliage/tree flicker on raw twin views.
#[inline]
pub fn relocate_unaligned_twin_view(va: u64, alignment: u64) -> u64 {
    let align = alignment.max(1);
    let rem = va % align;
    if rem == 0 {
        va
    } else {
        va.saturating_add(align - rem)
    }
}

/// Defers `retire_resource` by 3 frames (`STRATA_LISTED_REFS=1`) to eliminate
/// per-draw atomic refcount contention on dynamic descriptor slots.
#[derive(Debug, Default)]
pub struct DeferredSlotRetirer {
    pending: Vec<(u64, u64)>,
}

impl DeferredSlotRetirer {
    pub const RETIRE_DELAY_FRAMES: u64 = 3;

    pub fn retire_resource(&mut self, resource_id: u64, current_frame: u64) {
        self.pending.push((
            resource_id,
            current_frame.saturating_add(Self::RETIRE_DELAY_FRAMES),
        ));
    }

    /// Collect all resources whose 3-frame grace window has elapsed at `current_frame`.
    pub fn collect_ready(&mut self, current_frame: u64) -> Vec<u64> {
        let mut ready = Vec::new();
        self.pending.retain(|&(id, due_frame)| {
            if due_frame <= current_frame {
                ready.push(id);
                false
            } else {
                true
            }
        });
        ready
    }
}

// ============================================================================
// G10: Deterministic Static Sampler Creation Order Log (`static-samplers.txt`)
// ============================================================================

/// Persists static sampler creation order (`static-samplers.txt`) so driver
/// pipeline caches remain deterministic across runs.
#[derive(Debug, Default, Clone)]
pub struct StaticSamplerOrderLog {
    ordered: Vec<u64>,
}

impl StaticSamplerOrderLog {
    pub fn load(path: &std::path::Path) -> Self {
        let mut ordered = Vec::new();
        if let Ok(text) = std::fs::read_to_string(path) {
            for line in text.lines() {
                let trimmed = line.trim();
                let hex = trimmed.strip_prefix("0x").unwrap_or(trimmed);
                if let Ok(v) = u64::from_str_radix(hex, 16) {
                    if !ordered.contains(&v) {
                        ordered.push(v);
                    }
                }
            }
        }
        Self { ordered }
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let body = self
            .ordered
            .iter()
            .map(|h| format!("0x{h:016x}\n"))
            .collect::<String>();
        crate::present::write_atomic(path, body.as_bytes())
    }

    pub fn index_or_insert(&mut self, sampler_hash: u64) -> usize {
        if let Some(idx) = self.ordered.iter().position(|&h| h == sampler_hash) {
            idx
        } else {
            let idx = self.ordered.len();
            self.ordered.push(sampler_hash);
            idx
        }
    }

    pub fn ordered_hashes(&self) -> &[u64] {
        &self.ordered
    }
}

// ============================================================================
// #3: Placed Descriptor Normalization (`STRATA_PLACED_NORMAL`)
// #4: Zero-Refcount Dynamic Descriptor Slots (`STRATA_LISTED_REFS`) & `keep_ref`
// ============================================================================

thread_local! {
    static PLACED_NORMAL_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Test-only thread-local override for [`placed_normal_enabled`] so unit and
/// integration tests can toggle `STRATA_PLACED_NORMAL` without mutating process env.
#[doc(hidden)]
pub fn set_placed_normal_override_for_tests(value: Option<bool>) {
    PLACED_NORMAL_OVERRIDE.with(|cell| cell.set(value));
}

/// Cached process-wide check for `STRATA_PLACED_NORMAL` (default: enabled).
pub fn placed_normal_enabled() -> bool {
    if let Some(overridden) = PLACED_NORMAL_OVERRIDE.with(|cell| cell.get()) {
        return overridden;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| placed_normal_enabled_from(|k| crate::envx::var(k).ok()))
}

/// Whether placed descriptor normalization is enabled (default: true).
pub fn placed_normal_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_PLACED_NORMAL").is_none_or(|v| v.trim() != "0")
}

/// Zeroes ABI padding words (`resource[1]`, `resource[13]`) in a placed
/// `D3D12_RESOURCE_DESC` word image before deduplicating placed view shapes.
pub fn normalize_placed_resource_words(resource: &mut [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
}

/// Zeroes SRV `desc[3]` padding and inactive SRV/UAV union tail words based on
/// the view dimension so identical placed views hash to a single shape.
pub fn normalize_placed_view_words(desc: &mut [u32; 8], is_srv: bool, active_union_words: usize) {
    if is_srv {
        desc[3] = 0;
    }
    // SRV union starts at word 4 (Format, ViewDimension, Shader4ComponentMapping, pad);
    // UAV union starts at word 2 (Format, ViewDimension).
    let base = if is_srv { 4 } else { 2 };
    let keep = (base + active_union_words).min(desc.len());
    for word in &mut desc[keep..] {
        *word = 0;
    }
}

/// Whether zero-refcount list-view descriptor copying is enabled (`STRATA_LISTED_REFS` / `SCARLETT_LISTED_REFS`).
pub fn listed_refs_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_LISTED_REFS")
        .or_else(|| get("SCARLETT_LISTED_REFS"))
        .is_some_and(|v| v.trim() == "1")
}

/// Per-slot `keep_ref` resource retention table preventing use-after-free on
/// recycled buffers while a dynamic descriptor slot still references them.
#[derive(Debug, Default)]
pub struct DescriptorKeepRefTable {
    /// Whether zero-refcount list-view descriptor copying is active.
    pub zero_refcount_listed: bool,
    /// `slot_index -> retained resource handle/VA` (`keep_ref`).
    retained: HashMap<usize, u64>,
    /// Reference counts per retained resource VA.
    ref_counts: HashMap<u64, usize>,
}

impl DescriptorKeepRefTable {
    /// Extra submission grace margin before unpinning/freeing forgotten live
    /// shader-visible descriptor slots so concurrent worker threads recording
    /// thin lists cannot observe a use-after-free (ref: ReVIctory `4b86299`).
    pub const FORGOTTEN_UNPIN_GRACE_SUBMISSIONS: u64 = 64;

    pub fn new(zero_refcount_listed: bool) -> Self {
        Self {
            zero_refcount_listed,
            ..Default::default()
        }
    }

    /// Returns `true` when a forgotten descriptor slot has cleared the
    /// `submitted + queued + 64` unpin grace window (ref: ReVIctory `4b86299`).
    pub fn can_unpin_forgotten(
        forgotten_at_submit: u64,
        completed_submit: u64,
        queued_submits: u64,
    ) -> bool {
        completed_submit
            >= forgotten_at_submit
                .saturating_add(queued_submits)
                .saturating_add(Self::FORGOTTEN_UNPIN_GRACE_SUBMISSIONS)
    }

    /// Removes every live slot referencing `resource_va` and returns their
    /// sorted slot indices so the caller can immediately null out those host
    /// descriptor slots on resource destruction.
    pub fn release_resource(&mut self, resource_va: u64) -> Vec<usize> {
        let mut cleared = Vec::new();
        self.retained.retain(|&slot, &mut va| {
            if va == resource_va {
                cleared.push(slot);
                false
            } else {
                true
            }
        });
        self.ref_counts.remove(&resource_va);
        cleared.sort_unstable();
        cleared
    }

    /// Binds `resource_va` into `slot_index` with `keep_ref` retention.
    /// Releases any previously retained resource on that slot.
    pub fn bind_keep_ref(&mut self, slot_index: usize, resource_va: u64) {
        match self.retained.insert(slot_index, resource_va) {
            Some(prev) if prev == resource_va => {}
            Some(prev) => {
                self.decrement(prev);
                *self.ref_counts.entry(resource_va).or_insert(0) += 1;
            }
            None => {
                *self.ref_counts.entry(resource_va).or_insert(0) += 1;
            }
        }
    }

    /// Clears a batch of free dynamic slots and returns how many retained
    /// entries were unpinned.
    pub fn unpin_slots(&mut self, slots: &[u32]) -> usize {
        let mut unpinned = 0usize;
        for &slot in slots {
            if let Some(prev) = self.retained.remove(&(slot as usize)) {
                self.decrement(prev);
                unpinned += 1;
            }
        }
        unpinned
    }

    /// Copies a descriptor slot without bumping refcounts when `zero_refcount_listed`
    /// is enabled, or with `keep_ref` retention otherwise.
    pub fn copy_slot(&mut self, src_slot: usize, dst_slot: usize) {
        if self.zero_refcount_listed {
            return;
        }
        if let Some(&res) = self.retained.get(&src_slot) {
            if let Some(prev) = self.retained.insert(dst_slot, res) {
                if prev != res {
                    self.decrement(prev);
                    *self.ref_counts.entry(res).or_insert(0) += 1;
                }
            } else {
                *self.ref_counts.entry(res).or_insert(0) += 1;
            }
        }
    }

    /// Clears `slot_index` and drops its `keep_ref`.
    pub fn clear_slot(&mut self, slot_index: usize) {
        if let Some(prev) = self.retained.remove(&slot_index) {
            self.decrement(prev);
        }
    }

    /// Returns `true` if `resource_va` is still retained by at least one live descriptor slot.
    pub fn is_retained(&self, resource_va: u64) -> bool {
        self.ref_counts.get(&resource_va).copied().unwrap_or(0) > 0
    }

    fn decrement(&mut self, resource_va: u64) {
        if let Some(c) = self.ref_counts.get_mut(&resource_va) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.ref_counts.remove(&resource_va);
            }
        }
    }
}

#[cfg(test)]
mod extra_descriptor_tests {
    use super::*;

    #[test]
    fn placed_descriptor_normalization_zeroes_padding_and_union_tail() {
        let mut res = [0xDEAD_BEEFu32; 16];
        normalize_placed_resource_words(&mut res);
        assert_eq!(res[1], 0);
        assert_eq!(res[13], 0);
        assert_eq!(res[0], 0xDEAD_BEEF);

        let mut srv = [1, 2, 3, 0xFFFF_FFFF, 5, 6, 0xAAAA_AAAA, 0xBBBB_BBBB];
        normalize_placed_view_words(&mut srv, true, 2);
        assert_eq!(srv[3], 0);
        assert_eq!(srv[4], 5);
        assert_eq!(srv[5], 6);
        assert_eq!(srv[6], 0);
        assert_eq!(srv[7], 0);

        // UAV union starts at word 2 (Format, ViewDimension).
        let mut uav = [
            1,
            2,
            3,
            4,
            0xAAAA_AAAA,
            0xBBBB_BBBB,
            0xCCCC_CCCC,
            0xDDDD_DDDD,
        ];
        normalize_placed_view_words(&mut uav, false, 2);
        assert_eq!(uav[2], 3);
        assert_eq!(uav[3], 4);
        assert_eq!(uav[4], 0);
        assert_eq!(uav[7], 0);
    }

    #[test]
    fn keep_ref_multi_slot_refcount_and_unpin_slots() {
        let mut tbl = DescriptorKeepRefTable::new(false);
        tbl.bind_keep_ref(1, 0x1000);
        tbl.bind_keep_ref(2, 0x1000);
        assert!(tbl.is_retained(0x1000));
        tbl.clear_slot(1);
        assert!(tbl.is_retained(0x1000));
        assert_eq!(tbl.unpin_slots(&[2, 99]), 1);
        assert!(!tbl.is_retained(0x1000));

        let mut dyn_slots = DynamicSlots::new(128);
        let s0 = dyn_slots.alloc().unwrap();
        let _s1 = dyn_slots.alloc().unwrap();
        dyn_slots.release_many(&[s0]);
        let free = dyn_slots.collect_free_slots_in(0, 4);
        assert!(free.contains(&s0));

        let mut retirer =
            SequenceGatedDescriptorRetirer::with_grace(DEFAULT_RECORDING_GRACE_SUBMISSIONS);
        retirer.retire(7, 10);
        assert!(retirer.collect_ready(73).is_empty());
        assert_eq!(retirer.collect_ready(74), vec![7]);
    }

    #[test]
    fn keep_ref_retains_resources_and_zero_refcount_listed_skips_bump() {
        let mut tbl = DescriptorKeepRefTable::new(false);
        tbl.bind_keep_ref(0, 0x1000);
        assert!(tbl.is_retained(0x1000));
        tbl.copy_slot(0, 1);
        tbl.clear_slot(0);
        assert!(tbl.is_retained(0x1000)); // still retained by slot 1
        tbl.clear_slot(1);
        assert!(!tbl.is_retained(0x1000));

        let mut zero_rc = DescriptorKeepRefTable::new(true);
        zero_rc.bind_keep_ref(0, 0x2000);
        zero_rc.copy_slot(0, 1); // zero-refcount copy
        zero_rc.clear_slot(0);
        assert!(!zero_rc.is_retained(0x2000));
    }

    #[test]
    fn inplace_active_guards_cold_eviction() {
        let mut state = DescriptorState::new();
        assert!(state.can_evict_cold(0x5000));
        state.set_inplace_active(0x5000, true);
        assert!(state.is_inplace_active(0x5000));
        assert!(!state.can_evict_cold(0x5000));
        state.set_inplace_active(0x5000, false);
        assert!(state.can_evict_cold(0x5000));
    }
}

/// Typed descriptor slot kind used to emit safe typed null descriptors instead of
/// untyped zero words when clearing or deferring overwrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotKind {
    Empty,
    Cbv,
    BufferSrv,
    Texture2dSrv,
    Texture3dSrv,
    BufferUav,
    Texture2dUav,
    Sampler,
    AccelStruct,
}

impl SlotKind {
    /// Returns the typed null sentinel tag for this slot kind.
    pub const fn null_tag(self) -> u32 {
        match self {
            Self::Empty => 0,
            Self::Cbv => 0x0100_0000,
            Self::BufferSrv => 0x0200_0000,
            Self::Texture2dSrv => 0x0300_0000,
            Self::Texture3dSrv => 0x0400_0000,
            Self::BufferUav => 0x0500_0000,
            Self::Texture2dUav => 0x0600_0000,
            Self::Sampler => 0x0700_0000,
            Self::AccelStruct => 0x0800_0000,
        }
    }
}

/// Pending descriptor overwrite gated on active-list quiescence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredSlotWrite {
    pub slot_index: u32,
    pub kind: SlotKind,
    pub resource_va: u64,
    /// Minimum completed GPU sequence number required before applying this write.
    pub barrier_sequence: u64,
}

/// Gates live descriptor overwrites on active-list sequence barriers to eliminate
/// lease TOCTOU hazards, and emits typed `SlotKind` nulls when clearing slots.
#[derive(Debug, Default)]
pub struct DeferredDescriptorWriter {
    pending: Vec<DeferredSlotWrite>,
    live_slots: HashMap<u32, (SlotKind, u64)>,
    pub active_list_sequence: u64,
    pub completed_sequence: u64,
    pub applied_count: u64,
}

impl DeferredDescriptorWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a descriptor write. If `active_list_sequence > completed_sequence`,
    /// the write is deferred behind `active_list_sequence` to prevent live-list TOCTOU.
    pub fn write_or_defer(&mut self, slot_index: u32, kind: SlotKind, resource_va: u64) -> bool {
        if self.active_list_sequence > self.completed_sequence
            || self
                .pending
                .iter()
                .any(|write| write.slot_index == slot_index)
        {
            self.pending.push(DeferredSlotWrite {
                slot_index,
                kind,
                resource_va,
                barrier_sequence: self.active_list_sequence,
            });
            false
        } else {
            self.live_slots.insert(slot_index, (kind, resource_va));
            self.applied_count += 1;
            true
        }
    }

    /// Drain all deferred writes whose `barrier_sequence <= completed_sequence`.
    pub fn flush_deferred_writes(&mut self, completed_sequence: u64) -> usize {
        self.completed_sequence = self.completed_sequence.max(completed_sequence);
        let mut flushed = 0usize;
        let mut remaining = Vec::new();
        let mut blocked_slots = std::collections::HashSet::new();
        for w in self.pending.drain(..) {
            if w.barrier_sequence <= self.completed_sequence
                && !blocked_slots.contains(&w.slot_index)
            {
                self.live_slots
                    .insert(w.slot_index, (w.kind, w.resource_va));
                self.applied_count += 1;
                flushed += 1;
            } else {
                blocked_slots.insert(w.slot_index);
                remaining.push(w);
            }
        }
        self.pending = remaining;
        flushed
    }

    /// Clear a slot to its typed `SlotKind` null sentinel.
    pub fn clear_with_typed_null(&mut self, slot_index: u32, kind: SlotKind) -> u32 {
        self.write_or_defer(slot_index, kind, 0);
        kind.null_tag()
    }

    pub fn live_slot(&self, slot_index: u32) -> Option<(SlotKind, u64)> {
        self.live_slots.get(&slot_index).copied()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// Batch dynamic descriptor table releaser (`STRATA_BATCH_FREE=1`) and
/// tabled-bits lock reducer (`STRATA_TABLED_BITS`).
#[derive(Debug)]
pub struct BatchDescriptorReleaser {
    pub batch_free_enabled: bool,
    pub tabled_bits_enabled: bool,
    pending_releases: Vec<u32>,
    tabled_bits: Vec<u64>,
    pub batches_flushed: u64,
}

impl Default for BatchDescriptorReleaser {
    fn default() -> Self {
        let batch_free = crate::envx::var("STRATA_BATCH_FREE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let tabled_bits = crate::envx::var("STRATA_TABLED_BITS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        Self::new(batch_free, tabled_bits, 4096)
    }
}

impl BatchDescriptorReleaser {
    pub fn new(batch_free_enabled: bool, tabled_bits_enabled: bool, capacity_slots: usize) -> Self {
        Self {
            batch_free_enabled,
            tabled_bits_enabled,
            pending_releases: Vec::new(),
            tabled_bits: vec![0u64; capacity_slots.div_ceil(64).max(1)],
            batches_flushed: 0,
        }
    }

    /// Mark a slot as queued in the tabled-bits bitset so the texture queue lock
    /// is only acquired when the bit is set.
    pub fn mark_tabled(&mut self, slot: usize) {
        let word = slot / 64;
        if word >= self.tabled_bits.len() {
            self.tabled_bits.resize(word + 1, 0);
        }
        self.tabled_bits[word] |= 1u64 << (slot & 63);
    }

    pub fn is_tabled(&self, slot: usize) -> bool {
        if !self.tabled_bits_enabled {
            return true;
        }
        let word = slot / 64;
        self.tabled_bits
            .get(word)
            .is_some_and(|w| (*w & (1u64 << (slot & 63))) != 0)
    }

    pub fn queue_release(&mut self, table_id: u32) {
        self.pending_releases.push(table_id);
    }

    /// Flush all queued table releases under a single heap lock acquisition.
    pub fn flush_releases(&mut self) -> Vec<u32> {
        self.batches_flushed += 1;
        std::mem::take(&mut self.pending_releases)
    }
}

/// Hardware-clamped Root CBV descriptor table entry to prevent OOB CBV faults
/// on RDNA1 and strict hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClampedRootCbv {
    pub base_va: u64,
    pub clamped_size_bytes: u32,
}

impl ClampedRootCbv {
    /// Hardware-aligned 256-byte CBV size clamped to `max_cbv_bytes` (default 64 KiB).
    pub const MAX_HW_CBV_BYTES: u32 = 65_536;

    pub fn clamp(base_va: u64, requested_bytes: u32) -> Self {
        let aligned = requested_bytes.saturating_add(255) & !255;
        let clamped = aligned.clamp(256, Self::MAX_HW_CBV_BYTES);
        Self {
            base_va,
            clamped_size_bytes: clamped,
        }
    }
}

#[cfg(test)]
mod deferred_descriptor_tests {
    use super::*;

    #[test]
    fn later_slot_writes_do_not_overtake_pending_writes() {
        let mut writer = DeferredDescriptorWriter::new();
        writer.active_list_sequence = 10;
        assert!(!writer.write_or_defer(1, SlotKind::Sampler, 100));
        writer.active_list_sequence = 3;
        assert!(!writer.write_or_defer(1, SlotKind::Sampler, 200));
        assert!(!writer.write_or_defer(2, SlotKind::Sampler, 300));
        assert_eq!(writer.flush_deferred_writes(3), 1);
        assert_eq!(writer.live_slot(1), None);
        assert_eq!(writer.live_slot(2), Some((SlotKind::Sampler, 300)));
        assert_eq!(writer.flush_deferred_writes(10), 2);
        assert_eq!(writer.live_slot(1), Some((SlotKind::Sampler, 200)));
    }

    #[test]
    fn deferred_writes_respect_active_list_sequence_barrier() {
        let mut writer = DeferredDescriptorWriter::new();
        writer.active_list_sequence = 5;
        assert!(!writer.write_or_defer(7, SlotKind::Texture2dSrv, 0xABCD));
        assert_eq!(writer.pending_len(), 1);
        assert!(writer.live_slot(7).is_none());

        assert_eq!(writer.flush_deferred_writes(4), 0);
        assert_eq!(writer.flush_deferred_writes(5), 1);
        assert_eq!(writer.live_slot(7), Some((SlotKind::Texture2dSrv, 0xABCD)));
        assert_eq!(
            writer.clear_with_typed_null(7, SlotKind::Texture2dSrv),
            SlotKind::Texture2dSrv.null_tag()
        );
    }

    #[test]
    fn batch_release_tabled_bits_and_clamped_root_cbv() {
        let mut rel = BatchDescriptorReleaser::new(true, true, 128);
        assert!(!rel.is_tabled(42));
        rel.mark_tabled(42);
        assert!(rel.is_tabled(42));
        rel.queue_release(10);
        rel.queue_release(20);
        assert_eq!(rel.flush_releases(), vec![10, 20]);

        let cbv = ClampedRootCbv::clamp(0x1000, 100_000);
        assert_eq!(cbv.clamped_size_bytes, ClampedRootCbv::MAX_HW_CBV_BYTES);
        let small = ClampedRootCbv::clamp(0x1000, 1);
        assert_eq!(small.clamped_size_bytes, 256);
    }
}

// ============================================================================
// Items 7, 8, 17, 20, 21, 32, 36:
// - KEEP_SHOWN / KEEP_FULL texture view retention during async upload
// - BEFORE_FINE / PAGES_FINE fine-grained parallel descriptor heap/page sync
// - Renderer Port Patches 1, 3, 4, 5 (PORT_CONSTANTS, PORT_CBV, PORT_GUARD, PORT_JOURNAL)
// - Live wiring of port_router, heap_hooks, register_raw_twin, mirror_relaxed_cast,
//   depth_twin, and refresh_ranges
// ============================================================================

/// Whether rewritten texture descriptor slots retain the previous view while
/// an async upload is in-flight (`STRATA_KEEP_SHOWN`, default on).
pub fn keep_shown_enabled() -> bool {
    crate::envx::var("STRATA_KEEP_SHOWN")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// Whether full-mip previous texture views are retained until async upload finishes
/// (`STRATA_KEEP_FULL`, default on).
pub fn keep_full_enabled() -> bool {
    crate::envx::var("STRATA_KEEP_FULL")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// Fine-grained parallel descriptor heap sync switch (`STRATA_BEFORE_FINE`).
pub fn before_fine_enabled() -> bool {
    crate::envx::var("STRATA_BEFORE_FINE")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// Fine-grained parallel descriptor page sync switch (`STRATA_PAGES_FINE`).
pub fn pages_fine_enabled() -> bool {
    crate::envx::var("STRATA_PAGES_FINE")
        .ok()
        .is_none_or(|v| v.trim() != "0")
}

/// Renderer Port Patch 1 (`STRATA_PORT_CONSTANTS`).
pub fn port_constants_enabled() -> bool {
    crate::envx::var("STRATA_PORT_CONSTANTS")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

/// Renderer Port Patch 3 (`STRATA_PORT_CBV`).
pub fn port_cbv_enabled() -> bool {
    crate::envx::var("STRATA_PORT_CBV")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

/// Renderer Port Patch 4 (`STRATA_PORT_GUARD`).
pub fn port_guard_enabled() -> bool {
    crate::envx::var("STRATA_PORT_GUARD")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

/// Renderer Port Patch 5 (`STRATA_PORT_JOURNAL`).
pub fn port_journal_enabled() -> bool {
    crate::envx::var("STRATA_PORT_JOURNAL")
        .ok()
        .is_some_and(|v| v.trim() == "1")
}

/// Retains previous texture view VAs per descriptor slot while async uploads
/// are in-flight (`STRATA_KEEP_SHOWN` / `STRATA_KEEP_FULL`).
///
/// Lifetime contract:
/// - A rewrite is identified by its upload ticket. Completing an older ticket
///   never publishes a newer, still-uploading view.
/// - A view that stops being bound (replaced, superseded before its upload
///   finished, or swapped out on completion) is not released immediately: it
///   is retired behind the submission sequence that may last reference it and
///   handed back by [`Self::retire_completed`] only after that sequence
///   completed. The caller then releases the view and its backing resource.
///
/// Live-path status: no production descriptor update calls this yet; live
/// compute dispatches bind views and wait on their fence before returning.
#[derive(Debug, Default)]
pub struct RetainedTextureViews {
    pub keep_shown: bool,
    pub keep_full: bool,
    /// `slot_index -> rewrite waiting for its upload`.
    in_flight: HashMap<u32, PendingViewRewrite>,
    /// Views no longer bound, waiting for `retire_after` to complete.
    retiring: Vec<RetiredView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingViewRewrite {
    shown_va: u64,
    new_va: u64,
    upload_ticket: u64,
}

/// A view released from a slot, safe to destroy once `retire_after` completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredView {
    pub view_va: u64,
    pub retire_after: u64,
}

impl RetainedTextureViews {
    pub fn from_env() -> Self {
        Self {
            keep_shown: keep_shown_enabled(),
            keep_full: keep_full_enabled(),
            in_flight: HashMap::new(),
            retiring: Vec::new(),
        }
    }

    fn retire(&mut self, view_va: u64, retire_after: u64) {
        if view_va != 0 {
            self.retiring.push(RetiredView {
                view_va,
                retire_after,
            });
        }
    }

    /// Rewrites `slot_index` from `prev_va` to `new_va`, whose contents arrive
    /// with upload `upload_ticket`. `last_submit` is the latest submission
    /// sequence that may reference the currently bound view. Returns the view
    /// to bind now: with `keep_shown`, the view already shown stays bound until
    /// [`Self::complete_upload`].
    pub fn rewrite_slot(
        &mut self,
        slot_index: u32,
        prev_va: u64,
        new_va: u64,
        upload_ticket: u64,
        last_submit: u64,
    ) -> u64 {
        if self.keep_shown && prev_va != 0 {
            let shown_va = match self.in_flight.get(&slot_index).copied() {
                // A superseded rewrite never became visible, but its view may
                // be referenced by the pending upload: retire, don't drop.
                Some(pending) => {
                    self.retire(pending.new_va, last_submit);
                    pending.shown_va
                }
                None => prev_va,
            };
            self.in_flight.insert(
                slot_index,
                PendingViewRewrite {
                    shown_va,
                    new_va,
                    upload_ticket,
                },
            );
            shown_va
        } else {
            if let Some(pending) = self.in_flight.remove(&slot_index) {
                self.retire(pending.new_va, last_submit);
                self.retire(pending.shown_va, last_submit);
            } else if prev_va != new_va {
                self.retire(prev_va, last_submit);
            }
            new_va
        }
    }

    /// Completes upload `upload_ticket` for `slot_index` and returns the new
    /// view VA to bind, or `None` if the ticket was superseded or unknown. The
    /// previously shown view retires behind `last_submit`.
    pub fn complete_upload(
        &mut self,
        slot_index: u32,
        upload_ticket: u64,
        last_submit: u64,
    ) -> Option<u64> {
        let pending = self.in_flight.get(&slot_index).copied()?;
        if pending.upload_ticket != upload_ticket {
            return None;
        }
        self.in_flight.remove(&slot_index);
        if pending.shown_va != pending.new_va {
            self.retire(pending.shown_va, last_submit);
        }
        Some(pending.new_va)
    }

    /// Returns views whose last referencing submission has completed.
    pub fn retire_completed(&mut self, completed_submit: u64) -> Vec<RetiredView> {
        let (done, waiting): (Vec<_>, Vec<_>) = self
            .retiring
            .drain(..)
            .partition(|view| view.retire_after <= completed_submit);
        self.retiring = waiting;
        done
    }

    pub fn pending_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Views waiting for GPU completion before they may be released.
    pub fn retiring_count(&self) -> usize {
        self.retiring.len()
    }
}

/// Journal entry for Renderer Port Patch 5 (`STRATA_PORT_JOURNAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortJournalEntry {
    pub frame: u64,
    pub slot_index: u32,
    pub resource_va: u64,
    pub kind_tag: u8,
}

/// Ring journal recording ported descriptor/constant/CBV mutations (`STRATA_PORT_JOURNAL`).
#[derive(Debug, Default)]
pub struct PortJournal {
    pub enabled: bool,
    entries: Vec<PortJournalEntry>,
}

impl PortJournal {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: Vec::new(),
        }
    }

    pub fn record(&mut self, entry: PortJournalEntry) {
        if self.enabled {
            self.entries.push(entry);
        }
    }

    pub fn entries(&self) -> &[PortJournalEntry] {
        &self.entries
    }
}

impl DescriptorState {
    /// Fine-grained parallel descriptor heap/page sync (`STRATA_BEFORE_FINE` / `STRATA_PAGES_FINE`).
    /// Splits dirty spans into `chunk_size` slices when fine-grained mode is enabled.
    pub fn plan_fine_heap_sync(&mut self, chunk_size: u32) -> Vec<(u32, u32)> {
        let raw = self.sync_heap_spans_at_submit();
        if !before_fine_enabled() && !pages_fine_enabled() {
            return raw;
        }
        let step = chunk_size.max(1);
        let mut fine = Vec::with_capacity(raw.len());
        for (start, len) in raw {
            let mut off = 0;
            while off < len {
                let take = step.min(len - off);
                fine.push((start + off, take));
                off += take;
            }
        }
        fine
    }

    /// Routes a descriptor write through `PortDescriptorRouter` and `HeapWriteHookTable`
    /// (Item 17 live wiring).
    pub fn route_port_descriptor_write(
        &mut self,
        heap_id: u32,
        slot_index: u32,
        resource_va: u64,
    ) -> bool {
        let _seq = self.heap_hooks.on_heap_write(
            heap_id,
            slot_index,
            crate::heap_hooks::HeapWriteKind::Srv,
            resource_va,
        );
        if self.port_router.enabled {
            self.port_router
                .record_copy_site(crate::port_descriptors::DescriptorCopySite {
                    site_id: heap_id,
                    src_heap_va: resource_va,
                    src_slot: slot_index,
                    dst_heap_va: resource_va,
                    dst_slot: slot_index,
                    count: 1,
                });
        }
        self.write_or_defer_slot(slot_index, SlotKind::Texture2dSrv, resource_va)
    }

    /// `CopyDescriptorsSimple` raw-twin fast-path (Item 21): propagates raw-twin
    /// liveness from `src_va` to `dst_va` when copying descriptors.
    pub fn copy_descriptors_simple_fast_path(
        &mut self,
        src_va: u64,
        dst_va: u64,
        epoch: u64,
    ) -> bool {
        if self.is_raw_twin_live(src_va) {
            self.register_raw_twin(dst_va, epoch);
            true
        } else {
            false
        }
    }

    /// Wires `BindlessManager::mirror_relaxed_cast` into live render/UAV target binding (Item 20).
    pub fn mirror_relaxed_cast_target(
        &mut self,
        bindless: &mut crate::bindless::BindlessManager,
        canonical: crate::bindless::HardwareDesc,
        aliased_cast: crate::bindless::HardwareDesc,
        completed_copy_fence: u64,
        frame: u64,
    ) -> Option<crate::bindless::BindlessSlot> {
        bindless.mirror_relaxed_cast(canonical, aliased_cast, completed_copy_fence, frame)
    }

    /// Wires `depth_twin::DepthTwinRegistry` into descriptor state (Item 32).
    pub fn register_depth_uav_twin(
        &mut self,
        registry: &mut crate::depth_twin::DepthTwinRegistry,
        depth_resource_id: u64,
        width: u32,
        height: u32,
        depth_format: crate::depth_twin::DepthTwinFormat,
        epoch: u64,
    ) -> crate::depth_twin::DepthUavColourTwin {
        let twin = registry.get_or_create(depth_resource_id, width, height, depth_format);
        self.register_raw_twin(twin.colour_twin_id, epoch);
        twin
    }

    /// Wires `refresh_ranges::RefreshRanges` into descriptor updates (Item 36).
    pub fn mark_texture_refresh_range(
        &self,
        ranges: &mut crate::refresh_ranges::RefreshRanges,
        start: u64,
        end: u64,
    ) {
        ranges.insert(start, end);
    }
}

// ============================================================================
// Item 1.10: Per-Thread 256-Slot Dynamic Descriptor Chunking & Read-Lock Window Lookup
// ============================================================================

/// Default per-thread dynamic descriptor chunk size (256 slots).
pub const DEFAULT_DYNAMIC_CHUNK_SLOTS: u32 = 256;

/// Returns the per-thread dynamic descriptor chunk size (`STRATA_DYNAMIC_CHUNK`
/// or `STRATA_DYNAMIC_CHUNK`, default 256; `0` disables chunking).
pub fn dynamic_chunk_slots() -> u32 {
    dynamic_chunk_slots_from(|k| crate::envx::var(k).ok())
}

pub fn dynamic_chunk_slots_from<F: Fn(&str) -> Option<String>>(get: F) -> u32 {
    get("STRATA_DYNAMIC_CHUNK")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_DYNAMIC_CHUNK_SLOTS)
}

/// A thread-local slice of contiguous dynamic descriptor slots carved from a
/// global descriptor ring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThreadDescriptorChunk {
    pub next_slot: u32,
    pub end_slot: u32,
}

impl ThreadDescriptorChunk {
    #[inline]
    pub fn remaining(&self) -> u32 {
        self.end_slot.saturating_sub(self.next_slot)
    }

    #[inline]
    pub fn alloc(&mut self, count: u32) -> Option<u32> {
        if count == 0 || self.remaining() < count {
            return None;
        }
        let base = self.next_slot;
        self.next_slot += count;
        Some(base)
    }
}

/// Global dynamic descriptor ring that hands out 256-slot chunks per thread
/// so descriptor allocation avoids per-slot atomic/mutex contention.
#[derive(Debug)]
pub struct DynamicDescriptorChunkPool {
    chunk_size: u32,
    capacity: u32,
    next_global: std::sync::atomic::AtomicU32,
}

impl DynamicDescriptorChunkPool {
    pub fn new(capacity: u32, chunk_size: u32) -> Self {
        Self {
            chunk_size: chunk_size.max(1),
            capacity,
            next_global: std::sync::atomic::AtomicU32::new(0),
        }
    }

    pub fn from_env(capacity: u32) -> Self {
        let chunk = dynamic_chunk_slots();
        Self::new(capacity, if chunk == 0 { 1 } else { chunk })
    }

    /// Carves a fresh chunk of at least `min_slots` (rounded up to `chunk_size`)
    /// from the global ring. Returns `None` if capacity is exhausted.
    pub fn refill_chunk(&self, min_slots: u32) -> Option<ThreadDescriptorChunk> {
        let want = min_slots.max(self.chunk_size);
        let mut cur = self.next_global.load(std::sync::atomic::Ordering::Relaxed);
        loop {
            let end = cur.checked_add(want)?;
            if end > self.capacity {
                return None;
            }
            match self.next_global.compare_exchange_weak(
                cur,
                end,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(ThreadDescriptorChunk {
                        next_slot: cur,
                        end_slot: end,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Allocates `count` slots from `thread_chunk`, refilling from the global pool if needed.
    pub fn alloc_for_thread(
        &self,
        thread_chunk: &mut ThreadDescriptorChunk,
        count: u32,
    ) -> Option<u32> {
        if let Some(slot) = thread_chunk.alloc(count) {
            return Some(slot);
        }
        *thread_chunk = self.refill_chunk(count)?;
        thread_chunk.alloc(count)
    }

    pub fn reset_frame(&self) {
        self.next_global
            .store(0, std::sync::atomic::Ordering::Release);
    }
}

/// Read-lock window lookup cache with out-of-lock construction (Item 1.10).
/// Fast path takes a shared read lock; on miss, constructs the value outside any lock
/// before acquiring the write lock to insert.
#[derive(Debug)]
pub struct ReadLockWindowCache<K, V> {
    inner: std::sync::RwLock<std::collections::HashMap<K, V>>,
}

impl<K, V> Default for ReadLockWindowCache<K, V> {
    fn default() -> Self {
        Self {
            inner: std::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> ReadLockWindowCache<K, V> {
    pub fn get_or_build<F: FnOnce() -> V>(&self, key: K, build: F) -> V {
        if let Ok(guard) = self.inner.read() {
            if let Some(v) = guard.get(&key) {
                return v.clone();
            }
        }
        // Build outside the lock to avoid blocking concurrent readers.
        let built = build();
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.entry(key).or_insert(built).clone()
    }
}

// ============================================================================
// Item 1.14: Shader-Visible Descriptor Heap Range Guard (in_shader_heap)
// ============================================================================

/// Returns `true` iff `[at, at + len)` is a non-empty range strictly contained
/// within the placed shader-visible descriptor heap `[heap_base, heap_base + heap_len)`.
/// Rejects `len == 0` and uses saturating addition to prevent u64 overflow.
#[inline]
pub const fn in_shader_heap(heap_base: u64, heap_len: u64, at: u64, len: u64) -> bool {
    if len == 0 || heap_len == 0 {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let heap_end = heap_base.saturating_add(heap_len);
    at >= heap_base && end <= heap_end
}

#[cfg(test)]
mod descriptor_extension_tests {
    use super::*;

    #[test]
    fn retained_texture_views_keeps_old_view_until_upload_completes() {
        let mut r = RetainedTextureViews {
            keep_shown: true,
            keep_full: true,
            ..Default::default()
        };
        assert_eq!(r.rewrite_slot(7, 0x1000, 0x2000, 1, 10), 0x1000);
        assert_eq!(r.pending_count(), 1);
        assert_eq!(r.complete_upload(7, 1, 11), Some(0x2000));
        assert_eq!(r.pending_count(), 0);
        // The old view stays alive until submission 11 completed.
        assert!(r.retire_completed(10).is_empty());
        assert_eq!(
            r.retire_completed(11),
            vec![RetiredView {
                view_va: 0x1000,
                retire_after: 11
            }]
        );
    }

    #[test]
    fn superseded_upload_cannot_publish_newer_view_and_is_retired() {
        let mut r = RetainedTextureViews {
            keep_shown: true,
            ..Default::default()
        };
        assert_eq!(r.rewrite_slot(3, 0x1000, 0x2000, 1, 5), 0x1000);
        // Replaced before upload 1 finished: still showing 0x1000.
        assert_eq!(r.rewrite_slot(3, 0x2000, 0x3000, 2, 6), 0x1000);
        assert_eq!(r.complete_upload(3, 1, 7), None);
        assert_eq!(r.pending_count(), 1);
        assert_eq!(r.complete_upload(3, 2, 8), Some(0x3000));
        let mut retired: Vec<u64> = r
            .retire_completed(u64::MAX)
            .iter()
            .map(|v| v.view_va)
            .collect();
        retired.sort_unstable();
        assert_eq!(retired, [0x1000, 0x2000]);
        assert_eq!(r.retiring_count(), 0);
    }

    #[test]
    fn immediate_rewrite_retires_replaced_view_behind_in_flight_work() {
        let mut r = RetainedTextureViews::default();
        assert_eq!(r.rewrite_slot(1, 0x1000, 0x2000, 1, 4), 0x2000);
        assert_eq!(r.pending_count(), 0);
        assert!(r.retire_completed(3).is_empty());
        assert_eq!(r.retire_completed(4).len(), 1);
        // Rebinding the same view retires nothing.
        assert_eq!(r.rewrite_slot(1, 0x2000, 0x2000, 2, 5), 0x2000);
        assert_eq!(r.retiring_count(), 0);
    }

    #[test]
    fn copy_descriptors_simple_fast_path_propagates_raw_twin() {
        let mut state = DescriptorState::new();
        state.register_raw_twin(0xA000, 1);
        assert!(state.copy_descriptors_simple_fast_path(0xA000, 0xB000, 2));
        assert!(state.is_raw_twin_live(0xB000));
    }

    #[test]
    fn port_journal_records_when_enabled() {
        let mut j = PortJournal::new(true);
        j.record(PortJournalEntry {
            frame: 1,
            slot_index: 4,
            resource_va: 0xDEAD,
            kind_tag: 1,
        });
        assert_eq!(j.entries().len(), 1);
    }
}

// ============================================================================
// Item 1.9: ActiveListSeqs Multi-List Sequence Barrier Tracker
// ============================================================================

/// Tracks active command-list sequence numbers referencing descriptor slots so
/// live overwrites are deferred until every referencing list completes (Item 1.9).
#[derive(Debug, Default)]
pub struct ActiveListSeqs {
    active: std::collections::BTreeSet<u64>,
}

impl ActiveListSeqs {
    pub fn begin_list(&mut self, seq: u64) {
        self.active.insert(seq);
    }

    pub fn end_list(&mut self, seq: u64) {
        self.active.remove(&seq);
    }

    /// Highest active command-list sequence number, or `0` if no lists are active.
    pub fn max_active_seq(&self) -> u64 {
        self.active.iter().next_back().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }
}

// ============================================================================
// Item 1.19: Descriptor-Heap Unread-Page Race Retry & Texture-Sweep Mode
// ============================================================================

/// Tracks descriptor heap pages that lost a kernel-read/unmap race after write-watch
/// ack (`unread: Mutex<BTreeSet<usize>>`) so they are retried at the next submission (Item 1.19).
#[derive(Debug, Default)]
pub struct UnreadDescriptorPages {
    unread: std::sync::Mutex<std::collections::BTreeSet<usize>>,
}

impl UnreadDescriptorPages {
    pub fn mark_unread(&self, page_index: usize) {
        self.unread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(page_index);
    }

    /// Drains all unread page indices to retry at the next submission.
    pub fn take_for_retry(&self) -> Vec<usize> {
        let mut g = self.unread.lock().unwrap_or_else(|e| e.into_inner());
        let out: Vec<usize> = g.iter().copied().collect();
        g.clear();
        out
    }

    pub fn len(&self) -> usize {
        self.unread.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Texture-sweep mode (`STRATA_TEXTURE_SWEEP`, Item 1.19).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSweepMode {
    /// Disabled (`0` / `off`).
    Disabled,
    /// Sweep every `N` submissions (`count`).
    EveryNSubmissions(u64),
    /// Sweep active slots every submission (`active` / `1`).
    Active,
}

impl TextureSweepMode {
    pub fn from_env() -> Self {
        Self::from_lookup(|k| crate::envx::var(k).ok())
    }

    pub fn from_lookup<F: Fn(&str) -> Option<String>>(get: F) -> Self {
        let Some(raw) = get("STRATA_TEXTURE_SWEEP") else {
            return Self::Disabled;
        };
        let t = raw.trim().to_ascii_lowercase();
        match t.as_str() {
            "" | "0" | "off" | "false" => Self::Disabled,
            "active" | "1" | "on" | "true" => Self::Active,
            _ => t
                .parse::<u64>()
                .ok()
                .filter(|&n| n > 0)
                .map(Self::EveryNSubmissions)
                .unwrap_or(Self::Disabled),
        }
    }

    pub const fn should_sweep(self, submission_index: u64) -> bool {
        match self {
            Self::Disabled => false,
            Self::Active => true,
            Self::EveryNSubmissions(n) => n > 0 && submission_index % n == 0,
        }
    }
}

// ============================================================================
// Item 1.21: Copy Out-of-Reach Descriptor Tables Into Aside Ring
// ============================================================================

/// 3.5 GiB direct-REACH ceiling above which unplaced descriptor heaps (e.g.
/// console `amd_fidelityfx_upscaler_xbox.dll` on Series S) must be copied into
/// an aside ring so FSR4 upscaling passes bind valid descriptors (Item 1.21).
pub const DIRECT_REACH_LIMIT_BYTES: u64 = 3_584 * 1024 * 1024; // 3.5 GiB

/// Aside ring allocator for copying out-of-reach descriptor tables (> 3.5 GiB)
/// into direct-REACH GPU-visible memory (Item 1.21).
#[derive(Debug)]
pub struct OutOfReachDescriptorAsideRing {
    ring_base_va: u64,
    ring_capacity_bytes: u64,
    cursor: u64,
    pub copies_performed: u64,
}

impl OutOfReachDescriptorAsideRing {
    pub fn new(ring_base_va: u64, ring_capacity_bytes: u64) -> Self {
        Self {
            ring_base_va,
            ring_capacity_bytes: ring_capacity_bytes.max(64 * 1024),
            cursor: 0,
            copies_performed: 0,
        }
    }

    /// Returns `true` if `table_gpu_va` is above the 3.5 GiB direct REACH limit.
    #[inline]
    pub const fn is_out_of_reach(table_gpu_va: u64) -> bool {
        table_gpu_va >= DIRECT_REACH_LIMIT_BYTES
    }

    /// If `table_gpu_va` is out of reach, allocates a 256-byte-aligned slice in the
    /// aside ring and returns the relocated direct-REACH VA; otherwise returns `table_gpu_va`.
    pub fn relocate_if_out_of_reach(&mut self, table_gpu_va: u64, byte_size: u64) -> u64 {
        if !Self::is_out_of_reach(table_gpu_va) {
            return table_gpu_va;
        }
        let aligned = byte_size.max(256).next_multiple_of(256);
        if self.cursor.saturating_add(aligned) > self.ring_capacity_bytes {
            self.cursor = 0;
        }
        let dst_va = self.ring_base_va + self.cursor;
        self.cursor += aligned;
        self.copies_performed += 1;
        dst_va
    }
}

#[cfg(test)]
mod missing_descriptor_improvements_tests {
    use super::*;

    #[test]
    fn active_list_seqs_unread_pages_sweep_and_aside_ring() {
        let mut seqs = ActiveListSeqs::default();
        seqs.begin_list(5);
        seqs.begin_list(9);
        assert_eq!(seqs.max_active_seq(), 9);
        seqs.end_list(9);
        assert_eq!(seqs.max_active_seq(), 5);

        let unread = UnreadDescriptorPages::default();
        unread.mark_unread(12);
        unread.mark_unread(4);
        unread.mark_unread(12);
        assert_eq!(unread.take_for_retry(), vec![4, 12]);
        assert!(unread.is_empty());

        assert_eq!(
            TextureSweepMode::from_lookup(
                |k| (k == "STRATA_TEXTURE_SWEEP").then(|| "active".into())
            ),
            TextureSweepMode::Active
        );
        let every4 =
            TextureSweepMode::from_lookup(|k| (k == "STRATA_TEXTURE_SWEEP").then(|| "4".into()));
        assert_eq!(every4, TextureSweepMode::EveryNSubmissions(4));
        assert!(every4.should_sweep(8));
        assert!(!every4.should_sweep(7));

        let mut ring = OutOfReachDescriptorAsideRing::new(0x1000_0000, 1024 * 1024);
        // In-reach VA stays untouched
        assert_eq!(ring.relocate_if_out_of_reach(0x2000_0000, 512), 0x2000_0000);
        // Out-of-reach VA (> 3.5 GiB) is copied into aside ring
        let relocated = ring.relocate_if_out_of_reach(DIRECT_REACH_LIMIT_BYTES + 0x1000, 512);
        assert_eq!(relocated, 0x1000_0000);
        assert_eq!(ring.copies_performed, 1);
    }
}

// ============================================================================
// Sequence-Gated Descriptor Retirement
// ============================================================================

/// Fence/sequence-gated descriptor view retirement tracker ensuring replaced or
/// destroyed descriptor views remain alive until all in-flight GPU submissions
/// Default submission grace margin for parallel command-list recording threads
/// before a retired descriptor view handle is destroyed.
pub const DEFAULT_RECORDING_GRACE_SUBMISSIONS: u64 = 64;

/// referencing them have completed.
#[derive(Debug, Default)]
pub struct SequenceGatedDescriptorRetirer {
    pending: Vec<(u64, u64)>, // (view_handle_id, retire_after_seq)
    grace_submissions: u64,
}

impl SequenceGatedDescriptorRetirer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a retirer that holds views for `grace_submissions` additional
    /// submissions past `last_used_seq` to cover parallel recording threads.
    pub fn with_grace(grace_submissions: u64) -> Self {
        Self {
            pending: Vec::new(),
            grace_submissions,
        }
    }

    /// Schedule `view_id` for destruction once `completed_seq >= last_used_seq + grace_submissions`.
    pub fn retire(&mut self, view_id: u64, last_used_seq: u64) {
        self.pending.push((
            view_id,
            last_used_seq.saturating_add(self.grace_submissions),
        ));
    }

    /// Collect all views whose `last_used_seq <= completed_seq`.
    pub fn collect_ready(&mut self, completed_seq: u64) -> Vec<u64> {
        let mut ready = Vec::new();
        self.pending.retain(|&(id, seq)| {
            if completed_seq >= seq {
                ready.push(id);
                false
            } else {
                true
            }
        });
        ready
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
mod shader_heap_and_sequence_retire_tests {
    use super::*;

    #[test]
    fn in_shader_heap_rejects_zero_len_and_overflow() {
        assert!(in_shader_heap(0x1000, 0x1000, 0x1000, 0x40));
        assert!(in_shader_heap(0x1000, 0x1000, 0x1FC0, 0x40));
        // Zero-length rejected.
        assert!(!in_shader_heap(0x1000, 0x1000, 0x1000, 0));
        // Out of bounds rejected.
        assert!(!in_shader_heap(0x1000, 0x1000, 0x1FC1, 0x40));
        // Overflow rejected.
        assert!(!in_shader_heap(u64::MAX - 16, 16, u64::MAX - 8, 32));
    }

    #[test]
    fn sequence_gated_retirer_holds_views_until_gpu_completion() {
        let mut retirer = SequenceGatedDescriptorRetirer::new();
        retirer.retire(101, 5);
        retirer.retire(102, 8);
        assert!(retirer.collect_ready(4).is_empty());
        assert_eq!(retirer.collect_ready(5), vec![101]);
        assert_eq!(retirer.pending_count(), 1);
        assert_eq!(retirer.collect_ready(8), vec![102]);
        assert_eq!(retirer.pending_count(), 0);
    }

    #[test]
    fn live_placed_view_creation_normalizes_words_and_enforces_in_shader_heap() {
        let mut ds = DescriptorState::new();
        let heap_id = ds.create_heap(DescriptorHeapKind::CbvSrvUav, 8);
        let handle = ds.heaps[&heap_id].handle_at(2).unwrap();
        let oob_handle = ds.heaps[&heap_id].base_va + 8 * 32;

        let mut res = [0x1111_2222u32; 16];
        let mut view = [1, 2, 3, 0xDEAD_BEEF, 5, 6, 0xAAAA_AAAA, 0xBBBB_BBBB];
        let written = ds.create_placed_view_descriptor(handle, &mut res, &mut view, true, 2);
        assert_eq!(written, Some((heap_id, 2)));
        assert_eq!(res[1], 0);
        assert_eq!(res[13], 0);
        assert_eq!(view[3], 0);
        assert_eq!(view[4], 5);
        assert_eq!(view[5], 6);
        assert_eq!(view[6], 0);
        assert_eq!(view[7], 0);
        assert_eq!(ds.heaps[&heap_id].read(2).unwrap().words, view);

        // Out-of-heap handle is rejected by `in_shader_heap`.
        assert_eq!(
            ds.create_placed_view_descriptor(oob_handle, &mut res, &mut view, true, 3),
            None
        );
    }

    #[test]
    fn placed_normal_override_hook_toggles_without_mutating_env() {
        set_placed_normal_override_for_tests(Some(false));
        assert!(!placed_normal_enabled());
        let (res, view) = DescriptorState::canonical_placed_key(
            [0x1234_5678; 16],
            [1, 2, 3, 0xDEAD_BEEF, 5, 6, 7, 8],
            true,
            2,
        );
        assert_eq!(res[1], 0x1234_5678);
        assert_eq!(view[3], 0xDEAD_BEEF);

        set_placed_normal_override_for_tests(Some(true));
        assert!(placed_normal_enabled());
        let (res2, view2) = DescriptorState::canonical_placed_key(
            [0x1234_5678; 16],
            [1, 2, 3, 0xDEAD_BEEF, 5, 6, 7, 8],
            true,
            2,
        );
        assert_eq!(res2[1], 0);
        assert_eq!(view2[3], 0);
        assert_eq!(view2[5], 6);
        assert_eq!(view2[6], 0);
        assert_eq!(view2[7], 0);

        set_placed_normal_override_for_tests(None);
    }

    #[test]
    fn stray_sampler_in_view_heap_resource_release_and_unpin_grace() {
        let mut heap = DescriptorHeap::new(1, DescriptorHeapKind::CbvSrvUav, 0x1000_0000, 16);
        let non_zero = RawDescriptor { words: [0xAB; 8] };
        assert!(heap.write_view_checked(3, non_zero, true));
        assert_eq!(heap.read(3), Some(RawDescriptor::default()));
        assert_eq!(heap.stray_sampler_nulls(), 1);

        let mut keep = DescriptorKeepRefTable::new(false);
        keep.bind_keep_ref(2, 0xDEAD_0000);
        keep.bind_keep_ref(7, 0xDEAD_0000);
        keep.bind_keep_ref(9, 0xBEEF_0000);
        assert_eq!(keep.release_resource(0xDEAD_0000), vec![2, 7]);
        assert!(!keep.is_retained(0xDEAD_0000));
        assert!(keep.is_retained(0xBEEF_0000));

        assert!(!DescriptorKeepRefTable::can_unpin_forgotten(10, 73, 0));
        assert!(DescriptorKeepRefTable::can_unpin_forgotten(10, 74, 0));
        assert!(!DescriptorKeepRefTable::can_unpin_forgotten(10, 75, 2));
        assert!(DescriptorKeepRefTable::can_unpin_forgotten(10, 76, 2));
    }

    #[test]
    fn destroy_heap_evicts_caches_and_null_released_textures_clears_stale_slots() {
        let mut state = DescriptorState::new();
        let h1 = state.create_heap(DescriptorHeapKind::CbvSrvUav, 8);
        let h2 = state.create_heap(DescriptorHeapKind::CbvSrvUav, 8);
        state.defer_bindless_cbv(h1, 0, 0x1000, 256);
        state.defer_bindless_cbv(h2, 1, 0x2000, 256);
        state.preserve_unknown_view_format(h1, 0, 99);
        state.preserve_unknown_view_format(h2, 1, 100);

        let tex_va = 0x0000_1234_5678_0000u64;
        let desc = RawDescriptor {
            words: [
                tex_va as u32,
                ((tex_va >> 32) & 0xFFFF) as u32,
                4096,
                0,
                0,
                0,
                0,
                0,
            ],
        };
        state.heaps.get_mut(&h2).unwrap().write(2, desc);
        state.mark_texture_released(tex_va);
        assert_eq!(state.null_released_texture_slots(), 1);
        assert_eq!(
            state.heaps.get(&h2).unwrap().read(2),
            Some(RawDescriptor::default())
        );

        assert!(state.destroy_heap(h1));
        assert!(!state.destroy_heap(h1));
        assert_eq!(state.deferred_bindless_cbvs.len(), 1);
        assert_eq!(state.deferred_bindless_cbvs[0].0, h2);
        assert!(!state.unknown_view_formats.contains_key(&(h1, 0)));
        assert!(state.unknown_view_formats.contains_key(&(h2, 1)));
    }

    #[test]
    fn two_phase_dynamic_slot_release_unpins_and_frees() {
        let slots = std::sync::Mutex::new(DynamicSlots::new(16));
        let keep = std::sync::Mutex::new(DescriptorKeepRefTable::new(false));
        let s0 = slots.lock().unwrap().alloc().unwrap();
        let s1 = slots.lock().unwrap().alloc().unwrap();
        keep.lock().unwrap().bind_keep_ref(s0 as usize, 0xAAAA_0000);
        keep.lock().unwrap().bind_keep_ref(s1 as usize, 0xBBBB_0000);

        let (unpinned, freed) = release_slots_two_phase(&slots, &keep, &[s0, s1, 999]);
        assert_eq!(unpinned, 2);
        assert_eq!(freed, 2);
        assert_eq!(slots.lock().unwrap().allocated(), 0);
        assert!(!keep.lock().unwrap().is_retained(0xAAAA_0000));
        assert!(!keep.lock().unwrap().is_retained(0xBBBB_0000));
    }
}
