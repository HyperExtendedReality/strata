//! GPU Timeout Detection and Recovery (TDR) & breadcrumb FaultBook.
//!
//! Tracks submitted command-list breadcrumbs so that if Vulkan returns
//! `VK_ERROR_DEVICE_LOST`, Strata identifies the exact offending pass/shader,
//! records it in the fault book, and coordinates clean device recovery.

#[allow(unused_imports)]
use crate::memcount::Counted as _;
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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

/// Sign-extends a 48-bit canonical GPU virtual address when a driver (e.g. Intel)
/// reports high-canonical addresses with bits 48..63 zeroed.
pub const fn sign_extend_48bit_va(addr: u64) -> u64 {
    if (addr & 0x0000_8000_0000_0000) != 0 && (addr & 0xffff_0000_0000_0000) == 0 {
        addr | 0xffff_0000_0000_0000
    } else {
        addr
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
    let mut fault_addresses: Vec<u64> = addrs
        .iter()
        .map(|a| sign_extend_48bit_va(a.reported_address))
        .collect();
    if fault_addresses.is_empty() {
        for tok in description.split_whitespace() {
            let trimmed = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                && hex.len() >= 6
                && hex.len() <= 16
                && let Ok(addr) = u64::from_str_radix(hex, 16)
            {
                fault_addresses.push(sign_extend_48bit_va(addr));
            }
        }
    }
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
        if let (Some(amd), Some((buffer, _, _))) = (&amd_buffer_marker, amd_marker_buffer) {
            crate::gpu_times::mark_steps_in(device.handle(), amd.clone(), buffer);
        }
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
        let mem = match device.allocate_memory_counted(&alloc_ci, None) {
            Ok(m) => m,
            Err(_) => {
                device.destroy_buffer(buf, None);
                return None;
            }
        };
        if device.bind_buffer_memory(buf, mem, 0).is_err() {
            device.free_memory_counted(mem, None);
            device.destroy_buffer(buf, None);
            return None;
        }
        let ptr = match device.map_memory(mem, 0, 16, vk::MemoryMapFlags::empty()) {
            Ok(p) => p as *mut u32,
            Err(_) => {
                device.free_memory_counted(mem, None);
                device.destroy_buffer(buf, None);
                return None;
            }
        };
        for i in 0..4 {
            ptr.add(i).write_volatile(0);
        }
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

    /// Writes `seq` when the GPU reaches (`done == false`, top of pipe) or
    /// finishes (`done == true`, bottom of pipe) one draw or dispatch; see
    /// [`crate::pipeline_refused::work`]. AMD buffer markers only.
    pub unsafe fn mark_work(&self, cmd: vk::CommandBuffer, seq: u32, done: bool) {
        if let (Some(amd), Some((buf, _, _))) = (&self.amd_buffer_marker, self.amd_marker_buffer) {
            let (stage, offset) = if done {
                (vk::PipelineStageFlags::BOTTOM_OF_PIPE, 12)
            } else {
                (vk::PipelineStageFlags::TOP_OF_PIPE, 8)
            };
            amd.cmd_write_buffer_marker(cmd, stage, buf, offset, seq);
        }
    }

    /// Whether [`Self::mark_work`] writes anything.
    pub fn marks_work(&self) -> bool {
        self.amd_buffer_marker.is_some() && self.amd_marker_buffer.is_some()
    }

    /// `(last reached, last finished)` work sequence numbers.
    pub fn read_work_marks(&self) -> Option<(u32, u32)> {
        Some(self.work_marks()?.read())
    }

    /// The mapped marks, for a reader on another thread. It must be gone
    /// before [`Self::destroy`].
    pub(crate) fn work_marks(&self) -> Option<WorkMarks> {
        let (_, _, ptr) = self.amd_marker_buffer?;
        // SAFETY: the buffer holds the marker word and both marks.
        Some(WorkMarks::of(unsafe { ptr.add(2) }))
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
            device.free_memory_counted(mem, None);
        }
    }
}

/// Where the GPU writes the last reached and last finished work.
pub(crate) struct WorkMarks(*const u32);

// SAFETY: only read, and the owner outlives the reader ([`GpuMarkerEmitter::work_marks`]).
unsafe impl Send for WorkMarks {}

impl WorkMarks {
    /// `at` points at two readable words.
    pub(crate) fn of(at: *const u32) -> Self {
        Self(at)
    }

    pub(crate) fn read(&self) -> (u32, u32) {
        // SAFETY: per `of`.
        unsafe { (self.0.read_volatile(), self.0.add(1).read_volatile()) }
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

    /// Formats this diagnostic as a single-line JSON record suitable for
    /// appending to `strata-crash.log` / `strata-gpu-fault.log`.
    pub fn to_json_line(&self) -> String {
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let decoded = self.decoded_marker.map(|(sub, list, cmd, kind)| {
            serde_json::json!({
                "submission": sub,
                "list": list,
                "command": cmd,
                "kind": kind,
            })
        });
        serde_json::json!({
            "event": "gpu_device_lost",
            "timestamp_ms": timestamp_ms,
            "pid": std::process::id(),
            "backend": format!("{:?}", self.backend),
            "last_marker_word": self.last_marker_word.map(|w| format!("{w:#018x}")),
            "decoded_marker": decoded,
            "fault_address": self.fault_address.map(|a| format!("{a:#018x}")),
            "description": self.description,
        })
        .to_string()
    }
}

/// Callback invoked whenever a structured GPU device-fault diagnostic is emitted.
pub type FaultLogCallback = Arc<dyn Fn(&DeviceFaultDiagnostic) + Send + Sync>;

static FAULT_LOG_CALLBACK: Mutex<Option<FaultLogCallback>> = Mutex::new(None);

/// Registers a process-wide callback (e.g. `strata-hle` crash-log / IPC reporter)
/// invoked whenever `persist_device_fault` records a `VK_ERROR_DEVICE_LOST`.
pub fn register_fault_log_callback(cb: FaultLogCallback) {
    *FAULT_LOG_CALLBACK.lock().unwrap_or_else(|e| e.into_inner()) = Some(cb);
}

/// Clears the registered fault-log callback (primarily for tests).
pub fn clear_fault_log_callback() {
    *FAULT_LOG_CALLBACK.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Default cache directory used for one-shot sentinels and GPU fault logs.
pub fn default_cache_dir() -> PathBuf {
    if let Ok(dir) = crate::envx::var("STRATA_CACHE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(windows)]
    if let Ok(local) = crate::envx::var("LOCALAPPDATA") {
        if !local.is_empty() {
            return PathBuf::from(local).join("strata");
        }
    }
    #[cfg(not(windows))]
    if let Ok(xdg) = crate::envx::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("strata");
        }
    }
    std::env::temp_dir().join("strata")
}

/// Default crash-log file path for structured GPU fault diagnostics.
pub fn default_fault_log_path() -> PathBuf {
    if let Ok(path) = crate::envx::var("STRATA_CRASH_LOG") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    default_cache_dir().join("strata-crash.log")
}

/// Persists `diag` as a structured JSON line to `path` and invokes any registered
/// [`FaultLogCallback`].
pub fn persist_device_fault(diag: &DeviceFaultDiagnostic, path: &Path) -> std::io::Result<()> {
    if let Some(cb) = FAULT_LOG_CALLBACK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        cb(diag);
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(file, "{}", diag.to_json_line())?;
    file.flush()?;
    Ok(())
}

/// Filename of the one-shot sentinel that auto-arms `VK_EXT_device_fault` /
/// `VK_NV_device_diagnostic_checkpoints` / `VK_AMD_buffer_marker` on the next
/// start after a `VK_ERROR_DEVICE_LOST`.
pub const FAULT_MARKERS_SENTINEL_NAME: &str = "fault-markers-next-start";

/// Returns `true` when the user explicitly forces hardware fault markers on via
/// `STRATA_FAULT_MARKERS=1` or `STRATA_GPU_MARKERS=1`.
pub fn fault_markers_forced_by_env() -> bool {
    fault_markers_forced_from(|k| crate::envx::var(k).ok())
}

pub fn fault_markers_forced_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    for key in ["STRATA_FAULT_MARKERS", "STRATA_GPU_MARKERS"] {
        if let Some(v) = get(key) {
            let trimmed = v.trim();
            if trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("on")
            {
                return true;
            }
        }
    }
    false
}

/// One-shot sentinel file controller:
/// - Steady-state runs keep hardware checkpoint/marker overhead off unless forced.
/// - When `VK_ERROR_DEVICE_LOST` occurs without hardware markers active,
///   [`arm_for_next_start`] writes `fault-markers-next-start`.
/// - On the next boot, [`consume_on_boot`] detects and deletes the sentinel,
///   arming `VK_EXT_device_fault` / NV checkpoints / AMD buffer markers for that
///   single run only.
#[derive(Debug, Clone)]
pub struct FaultMarkerSentinel {
    path: PathBuf,
}

impl FaultMarkerSentinel {
    pub fn default_path() -> PathBuf {
        default_cache_dir().join(FAULT_MARKERS_SENTINEL_NAME)
    }

    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn default_location() -> Self {
        Self::new(Self::default_path())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns `true` if the sentinel currently exists on disk (without consuming it).
    pub fn is_armed(&self) -> bool {
        self.path.exists()
    }

    /// Arms hardware fault markers for the *next* run by writing the sentinel file.
    pub fn arm_for_next_start(&self, reason: &str) -> std::io::Result<()> {
        if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&self.path, format!("armed: {reason}\n"))
    }

    /// Consumes the sentinel on boot (one-shot): returns `true` iff the sentinel
    /// existed and was removed, so subsequent starts return to zero-overhead mode.
    pub fn consume_on_boot(&self) -> bool {
        match std::fs::remove_file(&self.path) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => {
                // File existed but could not be removed; still arm markers for this run.
                self.path.exists()
            }
        }
    }
}

/// Windows `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` TDR settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TdrRegistryConfig {
    /// `TdrLevel`: 0 = off (hard PC freeze), 1 = bugcheck (BSOD), 2 = recover VGA, 3 = recover (default).
    pub tdr_level: Option<u32>,
    /// `TdrDelay`: seconds before GPU reset (Windows default 2 s).
    pub tdr_delay_secs: Option<u32>,
    /// `TdrDdiDelay`: seconds allowed in DDI calls (Windows default 5 s).
    pub tdr_ddi_delay_secs: Option<u32>,
}

/// Result of evaluating Windows TDR registry settings during device init.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TdrPreflightStatus {
    Ok,
    DangerousTdrLevel { level: u32, warning: String },
}

/// Pure evaluation of Windows TDR registry values (cross-platform testable).
pub fn evaluate_tdr_registry(cfg: TdrRegistryConfig) -> TdrPreflightStatus {
    match cfg.tdr_level {
        Some(0) => TdrPreflightStatus::DangerousTdrLevel {
            level: 0,
            warning: format!(
                "[strata-gpu] WARNING: Windows TdrLevel=0 (TDR disabled; GPU hang will hard-freeze the PC; TdrDelay={:?}, TdrDdiDelay={:?})",
                cfg.tdr_delay_secs, cfg.tdr_ddi_delay_secs
            ),
        },
        Some(1) => TdrPreflightStatus::DangerousTdrLevel {
            level: 1,
            warning: format!(
                "[strata-gpu] WARNING: Windows TdrLevel=1 (TDR bugcheck enabled; GPU hang will trigger a BSOD; TdrDelay={:?}, TdrDdiDelay={:?})",
                cfg.tdr_delay_secs, cfg.tdr_ddi_delay_secs
            ),
        },
        _ => TdrPreflightStatus::Ok,
    }
}

/// Reads `TdrLevel`, `TdrDelay`, and `TdrDdiDelay` from
/// `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` on Windows.
/// Returns all `None` on non-Windows platforms.
pub fn read_windows_tdr_registry() -> TdrRegistryConfig {
    #[cfg(windows)]
    {
        type HKey = *mut std::ffi::c_void;
        const HKEY_LOCAL_MACHINE: HKey = 0x8000_0002usize as HKey;
        const KEY_READ: u32 = 0x20019;
        const REG_DWORD: u32 = 4;
        const ERROR_SUCCESS: i32 = 0;

        #[link(name = "advapi32")]
        unsafe extern "system" {
            fn RegOpenKeyExW(
                hkey: HKey,
                sub_key: *const u16,
                options: u32,
                sam_desired: u32,
                result: *mut HKey,
            ) -> i32;
            fn RegQueryValueExW(
                hkey: HKey,
                value_name: *const u16,
                reserved: *mut u32,
                reg_type: *mut u32,
                data: *mut u8,
                cb_data: *mut u32,
            ) -> i32;
            fn RegCloseKey(hkey: HKey) -> i32;
        }

        fn wide(s: &str) -> Vec<u16> {
            s.encode_utf16().chain(std::iter::once(0)).collect()
        }

        fn read_dword(hkey: HKey, name: &str) -> Option<u32> {
            let wname = wide(name);
            let mut ty: u32 = 0;
            let mut val: u32 = 0;
            let mut size: u32 = std::mem::size_of::<u32>() as u32;
            let rc = unsafe {
                RegQueryValueExW(
                    hkey,
                    wname.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    (&mut val as *mut u32).cast::<u8>(),
                    &mut size,
                )
            };
            if rc == ERROR_SUCCESS && ty == REG_DWORD && size == 4 {
                Some(val)
            } else {
                None
            }
        }

        let subkey = wide(r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers");
        let mut hkey: HKey = std::ptr::null_mut();
        let rc =
            unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, subkey.as_ptr(), 0, KEY_READ, &mut hkey) };
        if rc != ERROR_SUCCESS || hkey.is_null() {
            return TdrRegistryConfig::default();
        }
        let cfg = TdrRegistryConfig {
            tdr_level: read_dword(hkey, "TdrLevel"),
            tdr_delay_secs: read_dword(hkey, "TdrDelay"),
            tdr_ddi_delay_secs: read_dword(hkey, "TdrDdiDelay"),
        };
        unsafe {
            RegCloseKey(hkey);
        }
        cfg
    }
    #[cfg(not(windows))]
    {
        TdrRegistryConfig::default()
    }
}

/// Runs the Windows TDR registry preflight check at device init, logging a
/// warning if `TdrLevel` is `0` (hard freeze) or `1` (BSOD).
pub fn run_tdr_preflight_check() -> (TdrRegistryConfig, TdrPreflightStatus) {
    let cfg = read_windows_tdr_registry();
    let status = evaluate_tdr_registry(cfg);
    if let TdrPreflightStatus::DangerousTdrLevel { ref warning, .. } = status {
        eprintln!("{warning}");
    }
    (cfg, status)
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

    #[test]
    fn fault_marker_sentinel_is_strictly_one_shot() {
        let dir = std::env::temp_dir().join(format!("strata-sentinel-test-{}", std::process::id()));
        let sentinel = FaultMarkerSentinel::new(dir.join(FAULT_MARKERS_SENTINEL_NAME));
        let _ = std::fs::remove_file(sentinel.path());

        // Initially unarmed.
        assert!(!sentinel.is_armed());
        assert!(!sentinel.consume_on_boot());

        // Arming after VK_ERROR_DEVICE_LOST creates the sentinel.
        sentinel.arm_for_next_start("VK_ERROR_DEVICE_LOST").unwrap();
        assert!(sentinel.is_armed());

        // First boot consumes it and returns true.
        assert!(sentinel.consume_on_boot());
        assert!(!sentinel.is_armed());

        // Second boot sees it already consumed (one-shot!).
        assert!(!sentinel.consume_on_boot());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_device_fault_writes_json_and_invokes_callback() {
        let dir =
            std::env::temp_dir().join(format!("strata-fault-log-test-{}", std::process::id()));
        let log_path = dir.join("strata-crash.log");
        let _ = std::fs::remove_file(&log_path);

        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_cb = Arc::clone(&seen);
        register_fault_log_callback(Arc::new(move |diag| {
            seen_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(diag.description.clone());
        }));

        let word = encode_gpu_marker(12, 3, 45, 1);
        let diag = DeviceFaultDiagnostic::from_marker(
            FaultMarkerBackend::ExtDeviceFault,
            Some(word),
            Some(0xDEAD_BEEF_0000),
            "test GPU page fault",
        );
        persist_device_fault(&diag, &log_path).unwrap();
        clear_fault_log_callback();

        let contents = std::fs::read_to_string(&log_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(contents.trim()).unwrap();
        assert_eq!(parsed["event"], "gpu_device_lost");
        assert_eq!(parsed["backend"], "ExtDeviceFault");
        assert_eq!(parsed["description"], "test GPU page fault");
        assert_eq!(parsed["decoded_marker"]["submission"], 12);
        assert_eq!(parsed["decoded_marker"]["command"], 45);
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &["test GPU page fault".to_string()]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tdr_registry_preflight_warns_on_level_0_and_1_only() {
        assert_eq!(
            evaluate_tdr_registry(TdrRegistryConfig::default()),
            TdrPreflightStatus::Ok
        );
        assert_eq!(
            evaluate_tdr_registry(TdrRegistryConfig {
                tdr_level: Some(3),
                tdr_delay_secs: Some(2),
                tdr_ddi_delay_secs: Some(5),
            }),
            TdrPreflightStatus::Ok
        );

        match evaluate_tdr_registry(TdrRegistryConfig {
            tdr_level: Some(0),
            tdr_delay_secs: Some(2),
            tdr_ddi_delay_secs: Some(5),
        }) {
            TdrPreflightStatus::DangerousTdrLevel { level, warning } => {
                assert_eq!(level, 0);
                assert!(warning.contains("hard-freeze"));
            }
            other => panic!("expected DangerousTdrLevel(0), got {other:?}"),
        }

        match evaluate_tdr_registry(TdrRegistryConfig {
            tdr_level: Some(1),
            tdr_delay_secs: Some(2),
            tdr_ddi_delay_secs: Some(5),
        }) {
            TdrPreflightStatus::DangerousTdrLevel { level, warning } => {
                assert_eq!(level, 1);
                assert!(warning.contains("BSOD"));
            }
            other => panic!("expected DangerousTdrLevel(1), got {other:?}"),
        }
    }

    #[test]
    fn sign_extend_48bit_va_handles_truncated_high_canonical() {
        assert_eq!(sign_extend_48bit_va(0), 0);
        assert_eq!(
            sign_extend_48bit_va(0x0000_7fff_1234_0000),
            0x0000_7fff_1234_0000
        );
        assert_eq!(
            sign_extend_48bit_va(0x0000_b802_1004_0000),
            0xffff_b802_1004_0000
        );
        assert_eq!(
            sign_extend_48bit_va(0xffff_b802_1004_0000),
            0xffff_b802_1004_0000
        );
    }
}
