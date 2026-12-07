//! `mfplat.dll` – Media Foundation D3D12 -> D3D11 bridge (`MFResetDXGIDeviceManagerX`).
//!
//! Xbox GDK titles import `MFResetDXGIDeviceManagerX(IMFDXGIDeviceManager*, IUnknown*, UINT32)`
//! and pass an `ID3D12Device`. On Windows PC, `IMFDXGIDeviceManager::ResetDevice` expects a
//! multithread-protected `ID3D11Device` (with `VIDEO_SUPPORT | BGRA_SUPPORT`) and rejects
//! `ID3D12Device` directly. When a direct `ResetDevice` fails, this module queries the
//! D3D12 device's adapter LUID, creates a companion `ID3D11Device` on the same adapter,
//! enables `ID3D10Multithread::SetMultithreadProtected(TRUE)`, and retries `ResetDevice`.

#![allow(non_snake_case)]

use std::ffi::c_void;

pub const S_OK: i32 = 0;
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;

const D3D_DRIVER_TYPE_UNKNOWN: i32 = 0;
const D3D_DRIVER_TYPE_HARDWARE: i32 = 1;
const D3D_DRIVER_TYPE_WARP: i32 = 5;

const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
const D3D11_CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x800;
const D3D11_SDK_VERSION: u32 = 7;

const D3D_FEATURE_LEVELS: [u32; 4] = [
    0xb100, // D3D_FEATURE_LEVEL_11_1
    0xb000, // D3D_FEATURE_LEVEL_11_0
    0xa100, // D3D_FEATURE_LEVEL_10_1
    0xa000, // D3D_FEATURE_LEVEL_10_0
];

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Luid {
    pub low_part: u32,
    pub high_part: i32,
}

/// `ID3D10Multithread`: `{9B7E4E00-342C-4106-A19F-4F2704F689F0}`.
const IID_ID3D10_MULTITHREAD: Guid = Guid {
    data1: 0x9b7e_4e00,
    data2: 0x342c,
    data3: 0x4106,
    data4: [0xa1, 0x9f, 0x4f, 0x27, 0x04, 0xf6, 0x89, 0xf0],
};

/// `ID3D12Device`: `{189819F1-1DB6-4B57-BE54-1821339B85F7}`.
const IID_ID3D12_DEVICE: Guid = Guid {
    data1: 0x1898_19f1,
    data2: 0x1db6,
    data3: 0x4b57,
    data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
};

/// `IDXGIFactory4`: `{1BC6EA02-EF36-464F-BF0C-21CA39E5168A}`.
const IID_IDXGI_FACTORY4: Guid = Guid {
    data1: 0x1bc6_ea02,
    data2: 0xef36,
    data3: 0x464f,
    data4: [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
};

/// `IDXGIAdapter`: `{2411E7E1-12AC-4CCF-BD14-9798E8534DC0}`.
const IID_IDXGI_ADAPTER: Guid = Guid {
    data1: 0x2411_e7e1,
    data2: 0x12ac,
    data3: 0x4ccf,
    data4: [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
};

// Vtable slot indices
const IUNKNOWN_QUERY_INTERFACE: usize = 0;
const IUNKNOWN_RELEASE: usize = 2;
/// `IMFDXGIDeviceManager::ResetDevice` (after IUnknown[0..2], CloseDeviceHandle[3],
/// GetVideoService[4], LockDevice[5], OpenDeviceHandle[6] -> ResetDevice is slot 7).
const IMF_DXGI_DEVICE_MANAGER_RESET_DEVICE: usize = 7;
/// `ID3D10Multithread::SetMultithreadProtected` (after IUnknown[0..2], Enter[3], Leave[4] -> 5).
const ID3D10_MULTITHREAD_SET_PROTECTED: usize = 5;
/// `ID3D12Device::GetAdapterLuid` is vtable slot 43 on desktop/GDK `ID3D12Device`.
const ID3D12_DEVICE_GET_ADAPTER_LUID: usize = 43;
/// `IDXGIFactory4::EnumAdapterByLuid` is vtable slot 26.
const IDXGI_FACTORY4_ENUM_ADAPTER_BY_LUID: usize = 26;

type QueryInterfaceFn =
    unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
type ResetDeviceFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32;
type SetMultithreadProtectedFn = unsafe extern "system" fn(*mut c_void, i32) -> i32;
type GetAdapterLuidFn = unsafe extern "system" fn(*mut c_void, *mut Luid) -> *mut Luid;
type CreateDxgiFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
type EnumAdapterByLuidFn =
    unsafe extern "system" fn(*mut c_void, Luid, *const Guid, *mut *mut c_void) -> i32;
type D3D11CreateDeviceFn = unsafe extern "system" fn(
    pAdapter: *mut c_void,
    DriverType: i32,
    Software: *mut c_void,
    Flags: u32,
    pFeatureLevels: *const u32,
    FeatureLevels: u32,
    SDKVersion: u32,
    ppDevice: *mut *mut c_void,
    pFeatureLevel: *mut u32,
    ppImmediateContext: *mut *mut c_void,
) -> i32;

unsafe fn com_release(obj: *mut c_void) {
    if obj.is_null() {
        return;
    }
    unsafe {
        let vtbl = *(obj as *const *const usize);
        let release: ReleaseFn = std::mem::transmute(*vtbl.add(IUNKNOWN_RELEASE));
        release(obj);
    }
}

unsafe fn com_query_interface(obj: *mut c_void, iid: &Guid) -> Option<*mut c_void> {
    if obj.is_null() {
        return None;
    }
    unsafe {
        let vtbl = *(obj as *const *const usize);
        let qi: QueryInterfaceFn = std::mem::transmute(*vtbl.add(IUNKNOWN_QUERY_INTERFACE));
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = qi(obj, iid as *const Guid, &mut out);
        if hr >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }
}

unsafe fn manager_reset_device(manager: *mut c_void, device: *mut c_void, token: u32) -> i32 {
    unsafe {
        let vtbl = *(manager as *const *const usize);
        let reset: ResetDeviceFn =
            std::mem::transmute(*vtbl.add(IMF_DXGI_DEVICE_MANAGER_RESET_DEVICE));
        reset(manager, device, token)
    }
}

/// Enable `ID3D10Multithread::SetMultithreadProtected(TRUE)` on a D3D11 device as required
/// by `IMFDXGIDeviceManager::ResetDevice`.
unsafe fn enable_multithread_protection(d3d11_dev: *mut c_void) {
    unsafe {
        if let Some(mt) = com_query_interface(d3d11_dev, &IID_ID3D10_MULTITHREAD) {
            let vtbl = *(mt as *const *const usize);
            let set_protected: SetMultithreadProtectedFn =
                std::mem::transmute(*vtbl.add(ID3D10_MULTITHREAD_SET_PROTECTED));
            set_protected(mt, 1);
            com_release(mt);
        }
    }
}

/// Find the DXGI adapter matching `luid` (if non-zero) via `dxgi.dll!CreateDXGIFactory1`.
unsafe fn adapter_for_luid(luid: Luid) -> Option<*mut c_void> {
    if luid.low_part == 0 && luid.high_part == 0 {
        return None;
    }
    let create_addr = crate::loader::host_export("dxgi.dll", "CreateDXGIFactory1");
    if create_addr == 0 {
        return None;
    }
    unsafe {
        let create_factory: CreateDxgiFactory1Fn = std::mem::transmute(create_addr);
        let mut factory: *mut c_void = std::ptr::null_mut();
        if create_factory(&IID_IDXGI_FACTORY4, &mut factory) < 0 || factory.is_null() {
            return None;
        }
        let vtbl = *(factory as *const *const usize);
        let enum_luid: EnumAdapterByLuidFn =
            std::mem::transmute(*vtbl.add(IDXGI_FACTORY4_ENUM_ADAPTER_BY_LUID));
        let mut adapter: *mut c_void = std::ptr::null_mut();
        let hr = enum_luid(factory, luid, &IID_IDXGI_ADAPTER, &mut adapter);
        com_release(factory);
        if hr >= 0 && !adapter.is_null() {
            Some(adapter)
        } else {
            None
        }
    }
}

/// Create a companion D3D11 device (with video + BGRA support and multithread protection)
/// on the given adapter LUID so Windows' `IMFDXGIDeviceManager` can drive hardware MFTs.
pub unsafe fn create_d3d11_bridge(luid: Option<Luid>) -> Result<*mut c_void, i32> {
    let create_addr = crate::loader::host_export("d3d11.dll", "D3D11CreateDevice");
    if create_addr == 0 {
        return Err(E_FAIL);
    }
    unsafe {
        let create_device: D3D11CreateDeviceFn = std::mem::transmute(create_addr);
        let adapter = luid.and_then(|l| adapter_for_luid(l));

        let try_create =
            |adapter_ptr: *mut c_void, driver_type: i32, flags: u32| -> Result<*mut c_void, i32> {
                let mut dev: *mut c_void = std::ptr::null_mut();
                let mut ctx: *mut c_void = std::ptr::null_mut();
                let mut fl: u32 = 0;
                let hr = create_device(
                    adapter_ptr,
                    driver_type,
                    std::ptr::null_mut(),
                    flags,
                    D3D_FEATURE_LEVELS.as_ptr(),
                    D3D_FEATURE_LEVELS.len() as u32,
                    D3D11_SDK_VERSION,
                    &mut dev,
                    &mut fl,
                    &mut ctx,
                );
                if !ctx.is_null() {
                    com_release(ctx);
                }
                if hr >= 0 && !dev.is_null() {
                    enable_multithread_protection(dev);
                    Ok(dev)
                } else {
                    if !dev.is_null() {
                        com_release(dev);
                    }
                    Err(hr)
                }
            };

        let mut last_hr = E_FAIL;
        let flag_sets = [
            D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        ];

        // 1. Prefer the exact adapter matching the D3D12 device's LUID.
        if let Some(adapter_ptr) = adapter {
            for flags in flag_sets {
                match try_create(adapter_ptr, D3D_DRIVER_TYPE_UNKNOWN, flags) {
                    Ok(dev) => {
                        com_release(adapter_ptr);
                        return Ok(dev);
                    }
                    Err(hr) => last_hr = hr,
                }
            }
            com_release(adapter_ptr);
        }

        // 2. Fall back to default hardware adapter, then WARP.
        for driver_type in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
            for flags in flag_sets {
                match try_create(std::ptr::null_mut(), driver_type, flags) {
                    Ok(dev) => return Ok(dev),
                    Err(hr) => last_hr = hr,
                }
            }
        }

        Err(last_hr)
    }
}

/// Xbox GDK `MFResetDXGIDeviceManagerX(IMFDXGIDeviceManager*, IUnknown*, UINT32) -> HRESULT`.
pub unsafe extern "system" fn MFResetDXGIDeviceManagerX(
    pDeviceManager: *mut c_void,
    pDevice: *mut c_void,
    resetToken: u32,
) -> i32 {
    if pDeviceManager.is_null() || pDevice.is_null() {
        return E_POINTER;
    }

    unsafe {
        // First try passing the device directly (succeeds if already an ID3D11Device).
        let direct_hr = manager_reset_device(pDeviceManager, pDevice, resetToken);
        if direct_hr >= 0 {
            return direct_hr;
        }

        // Xbox titles pass an ID3D12Device; bridge via a companion D3D11 device on the same LUID.
        if let Some(d3d12_dev) = com_query_interface(pDevice, &IID_ID3D12_DEVICE) {
            let vtbl = *(d3d12_dev as *const *const usize);
            let get_luid: GetAdapterLuidFn =
                std::mem::transmute(*vtbl.add(ID3D12_DEVICE_GET_ADAPTER_LUID));
            let mut luid = Luid::default();
            get_luid(d3d12_dev, &mut luid);
            com_release(d3d12_dev);

            if let Ok(d3d11_dev) = create_d3d11_bridge(Some(luid)) {
                let bridge_hr = manager_reset_device(pDeviceManager, d3d11_dev, resetToken);
                com_release(d3d11_dev);
                return bridge_hr;
            }
        }

        direct_hr
    }
}

/// Resolves a Media Foundation media URL or console path (`file:///G:/...`,
/// `G:\movies\intro.mp4`, etc.) through the VFS for read access.
/// Returns `None` for non-local schemes (e.g. `http://`, `https://`) or empty paths.
pub fn resolve_media_path(vfs: &crate::vfs::Vfs, url_or_path: &str) -> Option<std::path::PathBuf> {
    let trimmed = url_or_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let decoded;
    let local = if lower.starts_with("file:///") {
        // file URLs percent-encode spaces and non-ASCII path bytes.
        decoded = percent_decode(&trimmed[8..]);
        decoded.as_str()
    } else if lower.starts_with("http://") || lower.starts_with("https://") {
        return None;
    } else {
        trimmed
    };
    Some(
        vfs.rewrite_for(local, crate::vfs::Intent::Read)
            .unwrap_or_else(|| std::path::PathBuf::from(local)),
    )
}

/// Decodes `%XX` escapes of a file URL path; malformed escapes stay literal and
/// non-UTF-8 results are replaced lossily.
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            )
        {
            out.push((h * 16 + l) as u8);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Opt-in local 16-bit PCM WAV capture writer (`STRATA_AUDIO_CAPTURE_WAV=<path>`).
/// Never activates unless explicitly configured with a local file path.
pub struct LocalWavCapture {
    file: std::fs::File,
    data_bytes: u32,
}

impl LocalWavCapture {
    /// Opens a local WAV capture file if `STRATA_AUDIO_CAPTURE_WAV` is set and non-empty.
    pub fn from_env(sample_rate: u32, channels: u16) -> std::io::Result<Option<Self>> {
        let Some(path) = crate::envx::var_os("STRATA_AUDIO_CAPTURE_WAV") else {
            return Ok(None);
        };
        if path.is_empty() {
            return Ok(None);
        }
        Self::create(std::path::Path::new(&path), sample_rate, channels).map(Some)
    }

    /// Creates a local 16-bit PCM WAV file at `path`.
    pub fn create(
        path: &std::path::Path,
        sample_rate: u32,
        channels: u16,
    ) -> std::io::Result<Self> {
        use std::io::Write;
        let ch = channels.max(1);
        let rate = sample_rate.max(1000);
        let byte_rate = rate.saturating_mul(u32::from(ch)).saturating_mul(2);
        let block_align = ch.saturating_mul(2);
        let mut file = std::fs::File::create(path)?;
        let mut hdr = [0u8; 44];
        hdr[0..4].copy_from_slice(b"RIFF");
        hdr[4..8].copy_from_slice(&36u32.to_le_bytes());
        hdr[8..12].copy_from_slice(b"WAVE");
        hdr[12..16].copy_from_slice(b"fmt ");
        hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
        hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
        hdr[22..24].copy_from_slice(&ch.to_le_bytes());
        hdr[24..28].copy_from_slice(&rate.to_le_bytes());
        hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
        hdr[32..34].copy_from_slice(&block_align.to_le_bytes());
        hdr[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
        hdr[36..40].copy_from_slice(b"data");
        hdr[40..44].copy_from_slice(&0u32.to_le_bytes());
        file.write_all(&hdr)?;
        Ok(Self {
            file,
            data_bytes: 0,
        })
    }

    /// Appends interleaved `f32` samples (clamped to `[-1.0, 1.0]`, quantized to PCM16).
    pub fn write_f32(&mut self, samples: &[f32]) -> std::io::Result<()> {
        use std::io::Write;
        let mut buf = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&q.to_le_bytes());
        }
        self.file.write_all(&buf)?;
        self.data_bytes = self.data_bytes.saturating_add(buf.len() as u32);
        Ok(())
    }

    /// Patches the RIFF and data chunk sizes in the WAV header.
    pub fn finish(mut self) -> std::io::Result<u32> {
        self.patch_header()?;
        Ok(self.data_bytes)
    }

    fn patch_header(&mut self) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let riff_size = 36u32.saturating_add(self.data_bytes);
        self.file.seek(SeekFrom::Start(4))?;
        self.file.write_all(&riff_size.to_le_bytes())?;
        self.file.seek(SeekFrom::Start(40))?;
        self.file.write_all(&self.data_bytes.to_le_bytes())?;
        self.file.flush()
    }
}

impl Drop for LocalWavCapture {
    fn drop(&mut self) {
        let _ = self.patch_header();
    }
}

/// Resolves `mfplat.dll` console-specific exports (`MFResetDXGIDeviceManagerX`).
pub fn resolve(dll_lower: &str, func_name: &str) -> Option<usize> {
    if dll_lower == "mfplat.dll" && func_name == "MFResetDXGIDeviceManagerX" {
        return Some(MFResetDXGIDeviceManagerX as *const () as usize);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn percent_decode_handles_escapes_and_malformed() {
        assert_eq!(percent_decode("G:/a%20b/c.mp4"), "G:/a b/c.mp4");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz%4"), "%zz%4");
        assert_eq!(percent_decode("%C3%A9"), "é");
    }

    #[test]
    fn null_pointers_return_e_pointer() {
        unsafe {
            assert_eq!(
                MFResetDXGIDeviceManagerX(std::ptr::null_mut(), std::ptr::null_mut(), 0),
                E_POINTER
            );
            assert_eq!(
                MFResetDXGIDeviceManagerX(0x1000 as *mut c_void, std::ptr::null_mut(), 1),
                E_POINTER
            );
            assert_eq!(
                MFResetDXGIDeviceManagerX(std::ptr::null_mut(), 0x1000 as *mut c_void, 1),
                E_POINTER
            );
        }
    }

    #[test]
    fn resolves_mfplat_export() {
        assert_eq!(
            resolve("mfplat.dll", "MFResetDXGIDeviceManagerX"),
            Some(MFResetDXGIDeviceManagerX as *const () as usize)
        );
        assert_eq!(resolve("mfplat.dll", "MFStartup"), None);
        assert_eq!(resolve("kernel32.dll", "MFResetDXGIDeviceManagerX"), None);
    }

    #[test]
    fn direct_reset_device_succeeds_for_compatible_device() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "system" fn mock_reset(
            _mgr: *mut c_void,
            _dev: *mut c_void,
            token: u32,
        ) -> i32 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            if token == 42 { S_OK } else { E_FAIL }
        }
        let mut vtbl = [0usize; 8];
        vtbl[IMF_DXGI_DEVICE_MANAGER_RESET_DEVICE] = mock_reset as *const () as usize;
        let mut mgr_obj: *const usize = vtbl.as_ptr();
        let mgr_ptr = (&mut mgr_obj as *mut *const usize).cast::<c_void>();
        let fake_dev = 0x2000usize as *mut c_void;

        let hr = unsafe { MFResetDXGIDeviceManagerX(mgr_ptr, fake_dev, 42) };
        assert_eq!(hr, S_OK);
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn resolve_media_path_handles_file_urls_and_rejects_remote() {
        let root = std::env::temp_dir().join(format!("strata-mf-media-{}", std::process::id()));
        let mut vfs = crate::vfs::Vfs::new();
        vfs.mount('G', &root);

        assert_eq!(
            resolve_media_path(&vfs, "file:///G:/movies/intro.mp4"),
            Some(root.join("movies").join("intro.mp4"))
        );
        assert_eq!(
            resolve_media_path(&vfs, r"G:\movies\intro.mp4"),
            Some(root.join("movies").join("intro.mp4"))
        );
        assert_eq!(resolve_media_path(&vfs, "https://example.com/v.mp4"), None);
        assert_eq!(resolve_media_path(&vfs, "   "), None);
    }

    #[test]
    fn local_wav_capture_writes_valid_riff_header_and_pcm() {
        let path = std::env::temp_dir().join(format!("strata-mf-cap-{}.wav", std::process::id()));
        let mut cap = LocalWavCapture::create(&path, 48_000, 2).unwrap();
        cap.write_f32(&[0.5, -0.5, 1.0, -1.0]).unwrap();
        let data_bytes = cap.finish().unwrap();
        assert_eq!(data_bytes, 8);

        let raw = std::fs::read(&path).unwrap();
        assert_eq!(raw.len(), 52);
        assert_eq!(&raw[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 44);
        assert_eq!(&raw[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(raw[40..44].try_into().unwrap()), 8);
        let _ = std::fs::remove_file(&path);
    }
}
