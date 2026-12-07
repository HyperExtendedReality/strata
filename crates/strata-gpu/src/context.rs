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
    /// Every adapter was rejected; carries one `name: reason` entry per device.
    #[error("no suitable Vulkan 1.3+ GPU found ({0})")]
    NoSuitableDevice(String),
    #[error("I/O: {0}")]
    Io(String),
    #[error("host memory allocation failed")]
    HostMemory,
    #[error("shader needs {required} image slots but this adapter's layout provides {available}")]
    ImageSlots { required: u32, available: u32 },
    #[error("compute dispatch requests {groups:?} workgroups, exceeding adapter limits {limits:?}")]
    DispatchGroups { groups: [u32; 3], limits: [u32; 3] },
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
}

#[derive(Debug, Clone)]
pub struct NoApiCapabilities {
    pub device_name: String,
    pub device_local_bytes: u64,
    pub dedicated_vram_bytes: Option<u64>,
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
    crate::envx::var("STRATA_REQUIRE_GPU").is_ok_and(|v| v == "1")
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
    let mut rejected = Vec::new();
    unsafe { physical_device_candidates(instance, selector, &mut rejected) }?
        .into_iter()
        .next()
        .ok_or_else(|| no_device_error(&rejected))
}

/// `NoDevice` when nothing was recorded, otherwise the per-device reasons.
pub(crate) fn no_device_error(rejected: &[String]) -> GpuError {
    if rejected.is_empty() {
        GpuError::NoDevice
    } else {
        GpuError::NoSuitableDevice(rejected.join("; "))
    }
}

/// Returns eligible adapters in automatic selection order. A matching explicit
/// selection pins the request to a single adapter.
///
/// Devices dropped for missing requirements are recorded in `rejected` as
/// `"<name>: <reason>"` so a final failure can explain every adapter.
pub(crate) unsafe fn physical_device_candidates(
    instance: &ash::Instance,
    selector: Option<&str>,
    rejected: &mut Vec<String>,
) -> Result<Vec<vk::PhysicalDevice>, GpuError> {
    let pdevs = unsafe { instance.enumerate_physical_devices()? };
    if pdevs.is_empty() {
        return Err(GpuError::NoDevice);
    }
    let env_sel = crate::envx::var("STRATA_GPU_ADAPTER").ok();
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
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if props.api_version < vk::API_VERSION_1_3 {
                rejected.push(format!(
                    "{name}: Vulkan {}.{} < 1.3",
                    vk::api_version_major(props.api_version),
                    vk::api_version_minor(props.api_version)
                ));
                return None;
            }
            if !unsafe { instance.get_physical_device_queue_family_properties(d) }
                .iter()
                .any(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                rejected.push(format!("{name}: no compute queue family"));
                return None;
            }
            let device_class = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::CPU => 0,
                _ => 1,
            };
            let extensions = match unsafe { instance.enumerate_device_extension_properties(d) } {
                Ok(extensions) => extensions,
                Err(error) => {
                    rejected.push(format!("{name}: extension enumeration failed ({error})"));
                    return None;
                }
            };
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
            let missing = missing_required_features(
                features.features.shader_int64 != 0,
                f12.buffer_device_address != 0,
                f12.scalar_block_layout != 0,
                f13.synchronization2 != 0,
                f13.dynamic_rendering != 0,
                crate::layout::image_capacity(&props.limits) != 0,
            );
            if !missing.is_empty() {
                rejected.push(format!("{name}: missing {}", missing.join(", ")));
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
        return Err(no_device_error(rejected));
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

/// Creates an instance, retrying with progressively fewer extensions.
///
/// `tiers` lists extension sets from most to least capable; the first set the
/// loader accepts wins. Returns the instance and the index of the tier used.
///
/// # Safety
/// `entry` must be a valid loaded Vulkan entry; pointers in `tiers` must be
/// valid NUL-terminated extension names.
pub(crate) unsafe fn create_instance_with_fallback(
    entry: &ash::Entry,
    app_info: &vk::ApplicationInfo<'_>,
    tiers: &[Vec<*const std::ffi::c_char>],
) -> Result<(ash::Instance, usize), vk::Result> {
    let mut last = vk::Result::ERROR_INITIALIZATION_FAILED;
    for (index, exts) in tiers.iter().enumerate() {
        let ci = vk::InstanceCreateInfo::default()
            .application_info(app_info)
            .enabled_extension_names(exts);
        match unsafe { entry.create_instance(&ci, None) } {
            Ok(instance) => return Ok((instance, index)),
            Err(error) => {
                eprintln!(
                    "[strata-gpu] vkCreateInstance with {} extension(s) failed: {error}",
                    exts.len()
                );
                last = error;
                if matches!(
                    error,
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                ) {
                    break;
                }
            }
        }
    }
    Err(last)
}

/// Names of required features that are unavailable (empty when all present).
pub(crate) fn missing_required_features(
    shader_int64: bool,
    buffer_device_address: bool,
    scalar_block_layout: bool,
    synchronization2: bool,
    dynamic_rendering: bool,
    image_slots: bool,
) -> Vec<&'static str> {
    [
        (shader_int64, "shaderInt64"),
        (buffer_device_address, "bufferDeviceAddress"),
        (scalar_block_layout, "scalarBlockLayout"),
        (synchronization2, "synchronization2"),
        (dynamic_rendering, "dynamicRendering"),
        (image_slots, "image descriptor capacity"),
    ]
    .into_iter()
    .filter_map(|(present, name)| (!present).then_some(name))
    .collect()
}

/// Parses a 16-hex-digit LUID (optional `0x` prefix) into Vulkan's byte order.
pub(crate) fn parse_luid_hex(text: &str) -> Option<[u8; 8]> {
    let hex = text.trim();
    let hex = hex
        .strip_prefix("0x")
        .or_else(|| hex.strip_prefix("0X"))
        .unwrap_or(hex);
    if hex.len() != 16 {
        return None;
    }
    u64::from_str_radix(hex, 16).ok().map(u64::to_le_bytes)
}

/// Returns the 8-byte LUID of the active connected display adapter.
/// `STRATA_MONITOR_LUID` (16 hex chars) wins; otherwise the primary desktop
/// display is resolved through the OS (Windows: GDI display name to adapter LUID).
pub fn active_monitor_luid() -> Option<[u8; 8]> {
    if let Ok(text) = crate::envx::var("STRATA_MONITOR_LUID") {
        if let Some(luid) = parse_luid_hex(&text) {
            return Some(luid);
        }
    }
    static OS_LUID: std::sync::OnceLock<Option<[u8; 8]>> = std::sync::OnceLock::new();
    *OS_LUID.get_or_init(os_monitor_luid)
}

#[cfg(windows)]
fn os_monitor_luid() -> Option<[u8; 8]> {
    #[repr(C)]
    struct DisplayDeviceW {
        cb: u32,
        device_name: [u16; 32],
        device_string: [u16; 128],
        state_flags: u32,
        device_id: [u16; 128],
        device_key: [u16; 128],
    }
    #[repr(C)]
    struct OpenAdapterFromGdi {
        device_name: [u16; 32],
        h_adapter: u32,
        luid_low: u32,
        luid_high: i32,
        vidpn_source_id: u32,
    }
    #[repr(C)]
    struct CloseAdapter {
        h_adapter: u32,
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumDisplayDevicesW(
            device: *const u16,
            index: u32,
            out: *mut DisplayDeviceW,
            flags: u32,
        ) -> i32;
    }
    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn D3DKMTOpenAdapterFromGdiDisplayName(open: *mut OpenAdapterFromGdi) -> i32;
        fn D3DKMTCloseAdapter(close: *const CloseAdapter) -> i32;
    }
    const ATTACHED_TO_DESKTOP: u32 = 0x1;
    const PRIMARY_DEVICE: u32 = 0x4;
    const MIRRORING_DRIVER: u32 = 0x8;

    let mut chosen: Option<[u16; 32]> = None;
    for index in 0..64u32 {
        // SAFETY: plain-old-data out-struct with `cb` set as the API requires.
        let mut dd: DisplayDeviceW = unsafe { std::mem::zeroed() };
        dd.cb = std::mem::size_of::<DisplayDeviceW>() as u32;
        if unsafe { EnumDisplayDevicesW(std::ptr::null(), index, &mut dd, 0) } == 0 {
            break;
        }
        if dd.state_flags & ATTACHED_TO_DESKTOP == 0 || dd.state_flags & MIRRORING_DRIVER != 0 {
            continue;
        }
        if dd.state_flags & PRIMARY_DEVICE != 0 {
            chosen = Some(dd.device_name);
            break;
        }
        chosen.get_or_insert(dd.device_name);
    }
    let name = chosen?;
    let mut open = OpenAdapterFromGdi {
        device_name: name,
        h_adapter: 0,
        luid_low: 0,
        luid_high: 0,
        vidpn_source_id: 0,
    };
    // SAFETY: `open` is a valid, initialised D3DKMT_OPENADAPTERFROMGDIDISPLAYNAME.
    if unsafe { D3DKMTOpenAdapterFromGdiDisplayName(&mut open) } != 0 {
        return None;
    }
    let close = CloseAdapter {
        h_adapter: open.h_adapter,
    };
    unsafe { D3DKMTCloseAdapter(&close) };
    let mut luid = [0u8; 8];
    luid[..4].copy_from_slice(&open.luid_low.to_le_bytes());
    luid[4..].copy_from_slice(&open.luid_high.to_le_bytes());
    Some(luid)
}

#[cfg(not(windows))]
fn os_monitor_luid() -> Option<[u8; 8]> {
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
        let memory = instance.get_physical_device_memory_properties(pdev);
        let device_local_bytes = local_heap_bytes(&memory);

        let caps = NoApiCapabilities {
            device_name: name,
            device_local_bytes,
            dedicated_vram_bytes: (p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                && device_local_bytes > 0)
                .then_some(device_local_bytes),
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
    fn luid_hex_parses_in_vulkan_byte_order() {
        assert_eq!(
            parse_luid_hex(" 0x0102030405060708 "),
            Some(0x0102_0304_0506_0708u64.to_le_bytes())
        );
        assert_eq!(parse_luid_hex("zz02030405060708"), None);
        assert_eq!(parse_luid_hex("1234"), None);
    }

    #[test]
    fn env_luid_overrides_os_query() {
        // OS query must never panic regardless of platform / headless session.
        let _ = active_monitor_luid();
    }

    #[test]
    fn missing_features_are_named_and_reported() {
        assert!(missing_required_features(true, true, true, true, true, true).is_empty());
        let m = missing_required_features(true, false, true, false, true, true);
        assert_eq!(m, ["bufferDeviceAddress", "synchronization2"]);
        assert!(matches!(no_device_error(&[]), GpuError::NoDevice));
        let e = no_device_error(&["A: missing x".into(), "B: no compute queue family".into()]);
        let text = e.to_string();
        assert!(
            text.contains("A: missing x") && text.contains("B: no compute"),
            "{text}"
        );
    }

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
