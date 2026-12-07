//! GPU Timeout Detection and Recovery (TDR) & breadcrumb FaultBook.
//!
//! Tracks submitted command-list breadcrumbs so that if Vulkan returns
//! `VK_ERROR_DEVICE_LOST`, Strata identifies the exact offending pass/shader,
//! records it in the fault book, and coordinates clean device recovery.

use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// Encodes `(submission, list, command, kind)` into a 64-bit GPU checkpoint/marker
/// for `VK_NV_device_diagnostic_checkpoints` / `VK_AMD_buffer_marker` (Item 11).
pub const fn encode_gpu_marker(submission: u16, list: u16, command: u16, kind: u16) -> u64 {
    ((submission as u64) << 48) | ((list as u64) << 32) | ((command as u64) << 16) | (kind as u64)
}

/// Decodes a 64-bit GPU checkpoint/marker back into `(submission, list, command, kind)`.
pub const fn decode_gpu_marker(word: u64) -> (u16, u16, u16, u16) {
    (
        ((word >> 48) & 0xFFFF) as u16,
        ((word >> 32) & 0xFFFF) as u16,
        ((word >> 16) & 0xFFFF) as u16,
        (word & 0xFFFF) as u16,
    )
}

/// Optional NVIDIA Nsight Aftermath bridge (`GFSDK_Aftermath_Lib.x64.dll` + `<hash>.spv` registry, Item 11).
#[derive(Debug, Default)]
pub struct AftermathBridge {
    pub dll_loaded: bool,
    shader_spv_paths: HashMap<u64, String>,
}

impl AftermathBridge {
    pub fn probe() -> Self {
        #[cfg(windows)]
        let dll_loaded = {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetModuleHandleA(name: *const i8) -> *mut std::ffi::c_void;
            }
            unsafe { !GetModuleHandleA(c"GFSDK_Aftermath_Lib.x64.dll".as_ptr()).is_null() }
        };
        #[cfg(not(windows))]
        let dll_loaded = false;
        Self {
            dll_loaded,
            shader_spv_paths: HashMap::new(),
        }
    }

    pub fn register_shader(&mut self, hash: u64, spv_path: impl Into<String>) {
        self.shader_spv_paths.insert(hash, spv_path.into());
    }

    pub fn lookup_shader(&self, hash: u64) -> Option<&str> {
        self.shader_spv_paths.get(&hash).map(String::as_str)
    }

    pub fn registered_shader_count(&self) -> usize {
        self.shader_spv_paths.len()
    }

    /// Correlates a suspected faulting shader hash with its registered `<hash>.spv` path (D1).
    pub fn correlate_fault_shader(&self, suspected_shader: Option<u64>) -> Option<(u64, String)> {
        let hash = suspected_shader?;
        let path = self.lookup_shader(hash)?.to_owned();
        Some((hash, path))
    }
}

/// Extracted `VK_EXT_device_fault` address & vendor diagnostic record (D1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtDeviceFaultReport {
    pub description: String,
    pub fault_addresses: Vec<u64>,
    pub vendor_info_names: Vec<String>,
}

/// Queries `VK_EXT_device_fault` (`vkGetDeviceFaultInfoEXT`) when the extension is enabled (D1).
///
/// # Safety
/// `instance` and `device` must be valid Vulkan handles with `VK_EXT_device_fault` enabled.
pub unsafe fn query_ext_device_fault_info(
    instance: &ash::Instance,
    device: &ash::Device,
) -> Option<ExtDeviceFaultReport> {
    let ext = ash::ext::device_fault::Device::new(instance, device);
    let mut counts = vk::DeviceFaultCountsEXT::default();
    if unsafe {
        (ext.fp().get_device_fault_info_ext)(device.handle(), &mut counts, std::ptr::null_mut())
    } != vk::Result::SUCCESS
    {
        return None;
    }
    let mut addrs =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendors =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    let mut info = vk::DeviceFaultInfoEXT::default();
    if !addrs.is_empty() {
        info.p_address_infos = addrs.as_mut_ptr();
    }
    if !vendors.is_empty() {
        info.p_vendor_infos = vendors.as_mut_ptr();
    }
    if unsafe { (ext.fp().get_device_fault_info_ext)(device.handle(), &mut counts, &mut info) }
        != vk::Result::SUCCESS
    {
        return None;
    }
    let description = unsafe { std::ffi::CStr::from_ptr(info.description.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let fault_addresses = addrs.iter().map(|a| a.reported_address).collect();
    let vendor_info_names = vendors
        .iter()
        .map(|v| {
            unsafe { std::ffi::CStr::from_ptr(v.description.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    Some(ExtDeviceFaultReport {
        description,
        fault_addresses,
        vendor_info_names,
    })
}

/// Hardware GPU marker / checkpoint emitter for `VK_NV_device_diagnostic_checkpoints`
/// and `VK_AMD_buffer_marker` with a software fallback (Item 11).
pub struct GpuMarkerEmitter {
    nv_checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    amd_buffer_marker: Option<ash::amd::buffer_marker::Device>,
    amd_marker_buffer: Option<(vk::Buffer, vk::DeviceMemory, *mut u32)>,
    last_emitted_marker: AtomicU64,
}

// Raw mapped pointer is only read/written under device lifetime and never aliased mutably.
unsafe impl Send for GpuMarkerEmitter {}
unsafe impl Sync for GpuMarkerEmitter {}

impl GpuMarkerEmitter {
    /// Creates a software-only emitter (no hardware extension active).
    pub fn software_only() -> Self {
        Self {
            nv_checkpoints: None,
            amd_buffer_marker: None,
            amd_marker_buffer: None,
            last_emitted_marker: AtomicU64::new(0),
        }
    }

    /// Creates an emitter backed by whichever hardware marker extension is enabled on the device.
    pub unsafe fn new(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
        nv_enabled: bool,
        amd_enabled: bool,
    ) -> Self {
        let nv_checkpoints = nv_enabled
            .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(instance, device));
        let amd_buffer_marker =
            amd_enabled.then(|| ash::amd::buffer_marker::Device::new(instance, device));
        let amd_marker_buffer = if amd_buffer_marker.is_some() {
            Self::alloc_amd_marker_buffer(instance, pdev, device)
        } else {
            None
        };
        Self {
            nv_checkpoints,
            amd_buffer_marker,
            amd_marker_buffer,
            last_emitted_marker: AtomicU64::new(0),
        }
    }

    unsafe fn alloc_amd_marker_buffer(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
    ) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u32)> {
        let buf_ci = vk::BufferCreateInfo::default()
            .size(16)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = device.create_buffer(&buf_ci, None).ok()?;
        let req = device.get_buffer_memory_requirements(buf);
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let needed = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type = (0..mem_props.memory_type_count).find(|&i| {
            (req.memory_type_bits & (1 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(needed)
        })?;
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let mem = match device.allocate_memory(&alloc_ci, None) {
            Ok(m) => m,
            Err(_) => {
                device.destroy_buffer(buf, None);
                return None;
            }
        };
        if device.bind_buffer_memory(buf, mem, 0).is_err() {
            device.free_memory(mem, None);
            device.destroy_buffer(buf, None);
            return None;
        }
        let ptr = match device.map_memory(mem, 0, 16, vk::MemoryMapFlags::empty()) {
            Ok(p) => p as *mut u32,
            Err(_) => {
                device.free_memory(mem, None);
                device.destroy_buffer(buf, None);
                return None;
            }
        };
        ptr.write_volatile(0);
        ptr.add(1).write_volatile(0);
        Some((buf, mem, ptr))
    }

    /// Active marker backend (excluding `VK_EXT_device_fault`, which is tracked separately).
    pub fn backend(&self) -> FaultMarkerBackend {
        if self.nv_checkpoints.is_some() {
            FaultMarkerBackend::NvCheckpoints
        } else if self.amd_buffer_marker.is_some() && self.amd_marker_buffer.is_some() {
            FaultMarkerBackend::AmdBufferMarker
        } else {
            FaultMarkerBackend::SoftwareBreadcrumbOnly
        }
    }

    /// Emits a 64-bit encoded `(submission, list, command, kind)` marker into `cmd`
    /// using `VK_NV_device_diagnostic_checkpoints` or `VK_AMD_buffer_marker` when available.
    pub unsafe fn emit_marker(
        &self,
        cmd: vk::CommandBuffer,
        submission: u16,
        list: u16,
        command: u16,
        kind: u16,
    ) -> u64 {
        let word = encode_gpu_marker(submission, list, command, kind);
        self.last_emitted_marker.store(word, Ordering::Release);
        if let Some(nv) = &self.nv_checkpoints {
            nv.cmd_set_checkpoint(cmd, word as usize as *const std::ffi::c_void);
        } else if let (Some(amd), Some((buf, _, _))) =
            (&self.amd_buffer_marker, self.amd_marker_buffer)
        {
            amd.cmd_write_buffer_marker(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                buf,
                0,
                word as u32,
            );
            amd.cmd_write_buffer_marker(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                buf,
                4,
                (word >> 32) as u32,
            );
        }
        word
    }

    /// Queries `VK_NV_device_diagnostic_checkpoints` from `queue` after `VK_ERROR_DEVICE_LOST`.
    pub unsafe fn query_nv_checkpoints(
        &self,
        queue: vk::Queue,
    ) -> Vec<(vk::PipelineStageFlags, u64)> {
        let Some(nv) = &self.nv_checkpoints else {
            return Vec::new();
        };
        let count = nv.get_queue_checkpoint_data_len(queue);
        if count == 0 {
            return Vec::new();
        }
        let mut data = vec![vk::CheckpointDataNV::default(); count];
        nv.get_queue_checkpoint_data(queue, &mut data);
        data.into_iter()
            .map(|c| (c.stage, c.p_checkpoint_marker as usize as u64))
            .collect()
    }

    /// Reads the last 64-bit marker written by `VK_AMD_buffer_marker`, if enabled.
    pub fn read_amd_marker(&self) -> Option<u64> {
        let (_, _, ptr) = self.amd_marker_buffer?;
        let (lo, hi) = unsafe { (ptr.read_volatile(), ptr.add(1).read_volatile()) };
        let word = (lo as u64) | ((hi as u64) << 32);
        (word != 0).then_some(word)
    }

    /// Returns the last software-recorded marker word, if any.
    pub fn last_marker_word(&self) -> Option<u64> {
        let w = self.last_emitted_marker.load(Ordering::Acquire);
        (w != 0).then_some(w)
    }

    /// Releases any host-visible AMD marker buffer resources.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        if let Some((buf, mem, _)) = self.amd_marker_buffer.take() {
            device.unmap_memory(mem);
            device.destroy_buffer(buf, None);
            device.free_memory(mem, None);
        }
    }
}

/// Hardware fault-telemetry backend active on the Vulkan device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultMarkerBackend {
    ExtDeviceFault,
    NvCheckpoints,
    AmdBufferMarker,
    SoftwareBreadcrumbOnly,
}

/// Structured diagnostic report collected on `VK_ERROR_DEVICE_LOST`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceFaultDiagnostic {
    pub backend: FaultMarkerBackend,
    pub last_marker_word: Option<u64>,
    pub decoded_marker: Option<(u16, u16, u16, u16)>,
    pub fault_address: Option<u64>,
    pub description: String,
}

impl DeviceFaultDiagnostic {
    pub fn from_marker(
        backend: FaultMarkerBackend,
        marker_word: Option<u64>,
        fault_address: Option<u64>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            backend,
            last_marker_word: marker_word,
            decoded_marker: marker_word.map(decode_gpu_marker),
            fault_address,
            description: description.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceHealth {
    Healthy,
    DeviceLost,
    Recovering,
    Recovered,
}

#[derive(Debug, Clone)]
pub struct Breadcrumb {
    pub seq: u64,
    pub label: String,
    pub shader_hash: u64,
    pub completed: bool,
}

#[derive(Debug, Clone)]
pub struct FaultRecord {
    pub recovery_attempt: u32,
    pub last_completed_seq: u64,
    pub suspected_pass: Option<String>,
    pub suspected_shader: Option<u64>,
}

/// Watchdog and breadcrumb fault-book for GPU TDR recovery.
#[derive(Debug)]
pub struct TdrController {
    pub health: DeviceHealth,
    next_seq: u64,
    breadcrumbs: VecDeque<Breadcrumb>,
    max_breadcrumbs: usize,
    pub faults: Vec<FaultRecord>,
    pub recovery_count: u32,
}

impl Default for TdrController {
    fn default() -> Self {
        Self::new()
    }
}

impl TdrController {
    pub fn new() -> Self {
        Self {
            health: DeviceHealth::Healthy,
            next_seq: 1,
            breadcrumbs: VecDeque::with_capacity(256),
            max_breadcrumbs: 256,
            faults: Vec::new(),
            recovery_count: 0,
        }
    }

    pub fn push_breadcrumb(&mut self, label: impl Into<String>, shader_hash: u64) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        if self.breadcrumbs.len() >= self.max_breadcrumbs {
            self.breadcrumbs.pop_front();
        }
        self.breadcrumbs.push_back(Breadcrumb {
            seq,
            label: label.into(),
            shader_hash,
            completed: false,
        });
        seq
    }

    pub fn mark_completed_up_to(&mut self, seq: u64) {
        for b in &mut self.breadcrumbs {
            if b.seq <= seq {
                b.completed = true;
            }
        }
    }

    /// Inspect a Vulkan result; if `ERROR_DEVICE_LOST`, log a fault record and enter recovery.
    pub fn check_vk_result(&mut self, result: vk::Result) -> DeviceHealth {
        if result == vk::Result::ERROR_DEVICE_LOST {
            self.health = DeviceHealth::DeviceLost;
            let last_done = self
                .breadcrumbs
                .iter()
                .rev()
                .find(|b| b.completed)
                .map_or(0, |b| b.seq);
            let suspect = self.breadcrumbs.iter().find(|b| !b.completed);
            self.recovery_count += 1;
            self.faults.push(FaultRecord {
                recovery_attempt: self.recovery_count,
                last_completed_seq: last_done,
                suspected_pass: suspect.map(|b| b.label.clone()),
                suspected_shader: suspect.map(|b| b.shader_hash),
            });
        }
        self.health
    }

    pub fn begin_recovery(&mut self) {
        self.health = DeviceHealth::Recovering;
        self.breadcrumbs.clear();
    }

    pub fn finish_recovery(&mut self) {
        self.health = DeviceHealth::Recovered;
    }

    /// Produces a unified [`DeviceFaultDiagnostic`] combining `GpuMarkerEmitter`
    /// (AMD buffer marker / software marker), `AftermathBridge` `<hash>.spv`
    /// correlation, and the latest breadcrumb fault record (D1).
    pub fn diagnose_device_lost(
        &self,
        emitter: &GpuMarkerEmitter,
        aftermath: &AftermathBridge,
        ext_fault: Option<&ExtDeviceFaultReport>,
    ) -> DeviceFaultDiagnostic {
        let marker_word = emitter
            .read_amd_marker()
            .or_else(|| emitter.last_marker_word());
        let backend = if ext_fault.is_some() {
            FaultMarkerBackend::ExtDeviceFault
        } else {
            emitter.backend()
        };
        let fault_address = ext_fault.and_then(|f| f.fault_addresses.first().copied());
        let last_fault = self.faults.last();
        let spv_hint = last_fault
            .and_then(|f| aftermath.correlate_fault_shader(f.suspected_shader))
            .map(|(h, p)| format!(" shader=0x{h:016x} ({p})"))
            .unwrap_or_default();
        let pass_hint = last_fault
            .and_then(|f| f.suspected_pass.as_deref())
            .map(|p| format!(" pass={p}"))
            .unwrap_or_default();
        let base_desc = ext_fault
            .map(|f| f.description.as_str())
            .unwrap_or("VK_ERROR_DEVICE_LOST");
        DeviceFaultDiagnostic::from_marker(
            backend,
            marker_word,
            fault_address,
            format!("{base_desc}{pass_hint}{spv_hint}"),
        )
    }
}

/// Logs a warning when a user override re-enables a known-TDR compute shader
/// (e.g., decal heap defrag), returning `true` if `shader_hash` matched.
pub fn warn_if_known_tdr_override(shader_hash: u64, known_tdr_hashes: &[u64]) -> bool {
    if known_tdr_hashes.contains(&shader_hash) {
        eprintln!(
            "[strata-gpu] WARNING: override re-enabled known-TDR compute shader 0x{shader_hash:016x}"
        );
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tdr_identifies_culprit_breadcrumb_and_recovers() {
        let mut tdr = TdrController::new();
        let s1 = tdr.push_breadcrumb("ShadowPass", 0x1111);
        let _s2 = tdr.push_breadcrumb("VolumetricFog", 0x2222);
        tdr.mark_completed_up_to(s1);

        assert_eq!(
            tdr.check_vk_result(vk::Result::ERROR_DEVICE_LOST),
            DeviceHealth::DeviceLost
        );
        assert_eq!(tdr.faults.len(), 1);
        assert_eq!(
            tdr.faults[0].suspected_pass.as_deref(),
            Some("VolumetricFog")
        );
        assert_eq!(tdr.faults[0].suspected_shader, Some(0x2222));

        tdr.begin_recovery();
        tdr.finish_recovery();
        assert_eq!(tdr.health, DeviceHealth::Recovered);

        assert!(warn_if_known_tdr_override(0xDEAD_BEEF, &[0xDEAD_BEEF]));
        assert!(!warn_if_known_tdr_override(0x1234, &[0xDEAD_BEEF]));
    }

    #[test]
    fn gpu_marker_encode_decode_and_diagnostic_roundtrip() {
        let word = encode_gpu_marker(0x1234, 0x0007, 0x0042, 0x0003);
        assert_eq!(decode_gpu_marker(word), (0x1234, 0x0007, 0x0042, 0x0003));

        let diag = DeviceFaultDiagnostic::from_marker(
            FaultMarkerBackend::NvCheckpoints,
            Some(word),
            Some(0xDEAD_0000),
            "NV checkpoint fault",
        );
        assert_eq!(diag.backend, FaultMarkerBackend::NvCheckpoints);
        assert_eq!(diag.last_marker_word, Some(word));
        assert_eq!(diag.decoded_marker, Some((0x1234, 0x0007, 0x0042, 0x0003)));
        assert_eq!(diag.fault_address, Some(0xDEAD_0000));
    }

    #[test]
    fn aftermath_bridge_registers_and_looks_up_shaders() {
        let mut bridge = AftermathBridge::probe();
        assert_eq!(bridge.registered_shader_count(), 0);
        bridge.register_shader(0xCAFE_BABE_1234_5678, "cache/cafebabe12345678.spv");
        assert_eq!(bridge.registered_shader_count(), 1);
        assert_eq!(
            bridge.lookup_shader(0xCAFE_BABE_1234_5678),
            Some("cache/cafebabe12345678.spv")
        );
        assert_eq!(bridge.lookup_shader(0x9999), None);
    }

    #[test]
    fn software_marker_emitter_tracks_last_emitted_word() {
        let emitter = GpuMarkerEmitter::software_only();
        assert_eq!(
            emitter.backend(),
            FaultMarkerBackend::SoftwareBreadcrumbOnly
        );
        assert_eq!(emitter.last_marker_word(), None);
        let word = unsafe { emitter.emit_marker(vk::CommandBuffer::null(), 5, 2, 19, 1) };
        assert_eq!(emitter.last_marker_word(), Some(word));
        assert_eq!(decode_gpu_marker(word), (5, 2, 19, 1));
    }

    #[test]
    fn d1_unified_device_lost_diagnosis_with_aftermath_and_ext_fault() {
        let mut tdr = TdrController::new();
        let s1 = tdr.push_breadcrumb("GBuffer", 0xAAAA);
        let _s2 = tdr.push_breadcrumb("RayTracePass", 0xBBBB);
        tdr.mark_completed_up_to(s1);
        tdr.check_vk_result(vk::Result::ERROR_DEVICE_LOST);

        let emitter = GpuMarkerEmitter::software_only();
        let word = unsafe { emitter.emit_marker(vk::CommandBuffer::null(), 9, 1, 4, 2) };
        let mut aftermath = AftermathBridge::probe();
        aftermath.register_shader(0xBBBB, "cache/000000000000bbbb.spv");

        let ext = ExtDeviceFaultReport {
            description: "page fault".into(),
            fault_addresses: vec![0xDEAD_BEEF_0000],
            vendor_info_names: vec!["SQC".into()],
        };
        let diag = tdr.diagnose_device_lost(&emitter, &aftermath, Some(&ext));
        assert_eq!(diag.backend, FaultMarkerBackend::ExtDeviceFault);
        assert_eq!(diag.last_marker_word, Some(word));
        assert_eq!(diag.fault_address, Some(0xDEAD_BEEF_0000));
        assert!(diag.description.contains("RayTracePass"));
        assert!(diag.description.contains("000000000000bbbb.spv"));
    }
}
