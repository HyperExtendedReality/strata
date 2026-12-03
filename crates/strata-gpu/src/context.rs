//! No-API Vulkan 1.3+ device & capability probe (`ash`).
//!
//! Queries and enables the exact hardware features that eliminate legacy API
//! abstractions for Xbox Series X|S workloads:
//! - `bufferDeviceAddress` (64-bit raw GPU pointers)
//! - `descriptorIndexing` (single global bindless texture/sampler heap)
//! - `dynamicRendering` (zero RenderPass / Framebuffer object churn)
//! - `subgroupSizeControl` (Wave32 / Wave64 awareness)
//! - `VK_EXT_external_memory_host` (zero-copy CPU-written title memory)
//! - `sparseResidencyImage2D` (64 KiB tiled aliased render targets)

use std::ffi::{CStr, CString};

use ash::vk;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("failed to load Vulkan loader: {0}")]
    Load(#[from] ash::LoadingError),
    #[error("Vulkan error: {0}")]
    Vk(#[from] vk::Result),
    #[error("no suitable Vulkan 1.3+ GPU found")]
    NoDevice,
    #[error("I/O: {0}")]
    Io(String),
    #[error("host memory allocation failed")]
    HostMemory,
    #[error("shader needs {required} image slots but this adapter's layout provides {available}")]
    ImageSlots { required: u32, available: u32 },
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
}

#[derive(Debug, Clone)]
pub struct NoApiCapabilities {
    pub device_name: String,
    pub api_version: (u32, u32, u32),
    pub buffer_device_address: bool,
    pub dynamic_rendering: bool,
    pub descriptor_indexing: bool,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub native_wave64: bool,
    pub sparse_image_2d: bool,
    pub external_memory_host: bool,
    pub max_push_constants_size: u32,
    pub image_slots: u32,
}

#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub index: usize,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub dedicated_vram_bytes: u64,
    pub api_version: (u32, u32, u32),
}

/// Returns `true` when `STRATA_REQUIRE_GPU=1` is set (CI hardware gate).
pub fn require_gpu_from_env() -> bool {
    std::env::var("STRATA_REQUIRE_GPU").is_ok_and(|v| v == "1")
}

/// Select a physical device using an optional `selector` (zero-based index or
/// case-insensitive name substring), falling back to `STRATA_GPU_ADAPTER` env
/// and then ranking eligible devices by type, mesh support and local memory.
///
/// # Safety
/// `instance` must be a valid Vulkan instance.
pub unsafe fn pick_physical_device(
    instance: &ash::Instance,
    selector: Option<&str>,
) -> Result<vk::PhysicalDevice, GpuError> {
    unsafe { physical_device_candidates(instance, selector) }?
        .into_iter()
        .next()
        .ok_or(GpuError::NoDevice)
}

/// Returns eligible adapters in automatic selection order. A matching explicit
/// selection pins the request to a single adapter.
pub(crate) unsafe fn physical_device_candidates(
    instance: &ash::Instance,
    selector: Option<&str>,
) -> Result<Vec<vk::PhysicalDevice>, GpuError> {
    let pdevs = unsafe { instance.enumerate_physical_devices()? };
    if pdevs.is_empty() {
        return Err(GpuError::NoDevice);
    }
    let env_sel = std::env::var("STRATA_GPU_ADAPTER").ok();
    let eff = selector
        .or(env_sel.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(sel) = eff {
        if let Ok(idx) = sel.parse::<usize>()
            && let Some(&dev) = pdevs.get(idx)
        {
            return Ok(vec![dev]);
        }
        let needle = sel.to_ascii_lowercase();
        for &d in &pdevs {
            let mut id_props = vk::PhysicalDeviceIDProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
            unsafe { instance.get_physical_device_properties2(d, &mut props2) };
            let props = props2.properties;
            let _device_luid = (id_props.device_luid_valid != 0).then_some(id_props.device_luid);
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .to_ascii_lowercase();
            let vid_did = format!("{:04x}:{:04x}", props.vendor_id, props.device_id);
            if name.contains(&needle) || vid_did == needle {
                return Ok(vec![d]);
            }
        }
        eprintln!(
            "strata-gpu: warning: STRATA_GPU_ADAPTER='{sel}' did not match any Vulkan adapter; falling back to auto-ranking"
        );
    }

    let monitor_luid = active_monitor_luid();
    let mut ranked: Vec<_> = pdevs
        .into_iter()
        .filter_map(|d| {
            let mut id_props = vk::PhysicalDeviceIDProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
            unsafe { instance.get_physical_device_properties2(d, &mut props2) };
            let props = props2.properties;
            let _device_luid = (id_props.device_luid_valid != 0).then_some(id_props.device_luid);
            if props.api_version < vk::API_VERSION_1_3
                || !unsafe { instance.get_physical_device_queue_family_properties(d) }
                    .iter()
                    .any(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                return None;
            }
            let device_class = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::CPU => 0,
                _ => 1,
            };
            let extensions = unsafe { instance.enumerate_device_extension_properties(d) }.ok()?;
            let has_extension = |name: &CStr| {
                extensions
                    .iter()
                    .any(|ext| unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) } == name)
            };
            let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f12)
                .push_next(&mut f13);
            if has_extension(ash::ext::mesh_shader::NAME) {
                features = features.push_next(&mut mesh);
            }
            unsafe { instance.get_physical_device_features2(d, &mut features) };
            if features.features.shader_int64 == 0
                || f12.buffer_device_address == 0
                || f12.scalar_block_layout == 0
                || f13.synchronization2 == 0
                || f13.dynamic_rendering == 0
                || crate::layout::image_capacity(&props.limits) == 0
            {
                return None;
            }
            let mut memory = vk::PhysicalDeviceMemoryProperties2::default();
            let mut budgets = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let budget_available = has_extension(ash::ext::memory_budget::NAME);
            if budget_available {
                memory = memory.push_next(&mut budgets);
            }
            unsafe { instance.get_physical_device_memory_properties2(d, &mut memory) };
            let memory = memory.memory_properties;
            let matches_active_monitor = _device_luid
                .zip(monitor_luid)
                .is_some_and(|(dev, mon)| dev == mon);
            Some((
                d,
                (
                    device_class,
                    matches_active_monitor,
                    mesh.mesh_shader != 0,
                    local_heap_headroom(&memory, budget_available.then_some(&budgets)),
                    local_heap_bytes(&memory),
                ),
            ))
        })
        .collect();
    ranked.sort_by_key(|&(_, rank)| std::cmp::Reverse(rank));
    if ranked.is_empty() {
        return Err(GpuError::NoDevice);
    }
    Ok(ranked.into_iter().map(|(device, _)| device).collect())
}

fn local_heap_bytes(memory: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    memory
        .memory_heaps_as_slice()
        .iter()
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .fold(0u64, |bytes, heap| bytes.saturating_add(heap.size))
}

fn local_heap_headroom(
    memory: &vk::PhysicalDeviceMemoryProperties,
    budgets: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
) -> u64 {
    memory
        .memory_heaps_as_slice()
        .iter()
        .enumerate()
        .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .fold(0u64, |bytes, (index, heap)| {
            let available = budgets.map_or(heap.size, |budget| {
                budget.heap_budget[index]
                    .min(heap.size)
                    .saturating_sub(budget.heap_usage[index])
            });
            bytes.saturating_add(available)
        })
}

/// Returns the 8-byte LUID of the active connected display adapter when
/// configured via `STRATA_MONITOR_LUID` (16 hex chars) or queried from the OS.
pub fn active_monitor_luid() -> Option<[u8; 8]> {
    if let Ok(hex) = std::env::var("STRATA_MONITOR_LUID") {
        let hex = hex.trim().trim_start_matches("0x");
        if hex.len() == 16 {
            if let Ok(val) = u64::from_str_radix(hex, 16) {
                return Some(val.to_le_bytes());
            }
        }
    }
    None
}

/// Enumerate all Vulkan physical devices with vendor/device IDs and dedicated VRAM.
pub fn enumerate_adapters() -> Result<Vec<AdapterInfo>, GpuError> {
    unsafe {
        let entry = ash::Entry::load()?;
        let app_name = CString::new("Strata").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = entry.create_instance(&create_info, None)?;
        let pdevs = instance.enumerate_physical_devices();
        if pdevs.is_err() {
            instance.destroy_instance(None);
        }
        let pdevs = pdevs?;
        let mut out = Vec::with_capacity(pdevs.len());
        for (index, pdev) in pdevs.into_iter().enumerate() {
            let props = instance.get_physical_device_properties(pdev);
            let mem = instance.get_physical_device_memory_properties(pdev);
            let vram = local_heap_bytes(&mem);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let v = props.api_version;
            out.push(AdapterInfo {
                index,
                device_name: name,
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                device_type: props.device_type,
                dedicated_vram_bytes: vram,
                api_version: (
                    vk::api_version_major(v),
                    vk::api_version_minor(v),
                    vk::api_version_patch(v),
                ),
            });
        }
        instance.destroy_instance(None);
        Ok(out)
    }
}

/// Probe the primary discrete/integrated GPU (or `STRATA_GPU_ADAPTER`) for Strata's No-API requirements.
pub fn probe_capabilities() -> Result<NoApiCapabilities, GpuError> {
    probe_capabilities_for(None)
}

/// Probe a specific GPU adapter selected by index or name substring.
pub fn probe_capabilities_for(selector: Option<&str>) -> Result<NoApiCapabilities, GpuError> {
    unsafe {
        let entry = ash::Entry::load()?;
        let app_name = CString::new("Strata").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = entry.create_instance(&create_info, None)?;

        let pdev = match pick_physical_device(&instance, selector) {
            Ok(device) => device,
            Err(error) => {
                instance.destroy_instance(None);
                return Err(error);
            }
        };
        let exts = match instance.enumerate_device_extension_properties(pdev) {
            Ok(exts) => exts,
            Err(error) => {
                instance.destroy_instance(None);
                return Err(error.into());
            }
        };

        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_size_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_props)
            .push_next(&mut subgroup_size_props);
        instance.get_physical_device_properties2(pdev, &mut props2);

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f12)
            .push_next(&mut f13);
        instance.get_physical_device_features2(pdev, &mut feats2);

        let sparse_image_2d = feats2.features.sparse_residency_image2_d == vk::TRUE;

        let has_ext = |name: &CStr| {
            exts.iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name)
        };

        let p = &props2.properties;
        let name = CStr::from_ptr(p.device_name.as_ptr())
            .to_string_lossy()
            .into_owned();
        let v = p.api_version;
        let max_push_constants_size = p.limits.max_push_constants_size;

        let caps = NoApiCapabilities {
            device_name: name,
            api_version: (
                vk::api_version_major(v),
                vk::api_version_minor(v),
                vk::api_version_patch(v),
            ),
            buffer_device_address: f12.buffer_device_address == vk::TRUE,
            dynamic_rendering: f13.dynamic_rendering == vk::TRUE,
            descriptor_indexing: f12.descriptor_indexing == vk::TRUE
                && f12.runtime_descriptor_array == vk::TRUE,
            subgroup_size: subgroup_props.subgroup_size,
            min_subgroup_size: subgroup_size_props.min_subgroup_size,
            max_subgroup_size: subgroup_size_props.max_subgroup_size,
            native_wave64: subgroup_size_props.max_subgroup_size >= 64,
            sparse_image_2d,
            external_memory_host: has_ext(ash::ext::external_memory_host::NAME),
            max_push_constants_size,
            image_slots: crate::layout::image_capacity(&p.limits),
        };

        instance.destroy_instance(None);
        Ok(caps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_memory_score_uses_available_local_budgets() {
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            ..Default::default()
        };
        memory.memory_heaps[0] = vk::MemoryHeap {
            size: 100,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        memory.memory_heaps[1] = vk::MemoryHeap {
            size: 250,
            flags: vk::MemoryHeapFlags::empty(),
        };
        memory.memory_heaps[2] = vk::MemoryHeap {
            size: 300,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        budget.heap_budget[..3].copy_from_slice(&[80, 150, 122]);
        budget.heap_usage[..3].copy_from_slice(&[40, 10, 150]);
        assert_eq!(local_heap_headroom(&memory, Some(&budget)), 40);
        assert_eq!(local_heap_headroom(&memory, None), 400);
    }
}
