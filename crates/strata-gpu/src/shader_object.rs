//! `VK_EXT_shader_object` stage-object manager, persistent `.sobj` binary/delta
//! disk cache, and RAM-bounded background warming (`STRATA_SHADER_OBJECT`,
//! `STRATA_WARM_OBJECTS`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

use ash::vk;

/// Magic header for Strata shader-object binary cache files (`STRSOBJ1`).
pub const SOBJ_MAGIC: &[u8; 8] = b"STRSOBJ1";
/// Maximum shader objects warmed eagerly at startup.
pub const MAX_WARM_OBJECTS: usize = 8192;
/// Minimum RAM budget for background shader-object warming (16 MiB).
pub const MIN_WARM_RAM_BYTES: u64 = 16 << 20;
/// Maximum RAM budget for background shader-object warming (256 MiB).
pub const MAX_WARM_RAM_BYTES: u64 = 256 << 20;

/// Policy for `STRATA_SHADER_OBJECT` (`auto` | `1` | `0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShaderObjectPolicy {
    #[default]
    Auto,
    ForceOn,
    Off,
}

impl ShaderObjectPolicy {
    pub fn from_env() -> Self {
        Self::parse(crate::envx::var("STRATA_SHADER_OBJECT").ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "false" | "off" | "no") => Self::Off,
            Some("1" | "true" | "on" | "yes") => Self::ForceOn,
            _ => Self::Auto,
        }
    }

    pub fn is_active(self, device_supported: bool) -> bool {
        match self {
            Self::Off => false,
            Self::Auto | Self::ForceOn => device_supported,
        }
    }
}

/// Whether background shader-object binary pre-warming (`STRATA_WARM_OBJECTS`) is enabled.
pub fn warm_objects_enabled() -> bool {
    parse_warm_objects(crate::envx::var("STRATA_WARM_OBJECTS").ok().as_deref())
}

fn parse_warm_objects(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Computes the dynamic RAM budget for background shader-object warming:
/// `clamp(available_ram / 64, 16 MiB, 256 MiB)`.
pub fn warm_ram_budget(available_ram_bytes: u64) -> u64 {
    (available_ram_bytes / 64).clamp(MIN_WARM_RAM_BYTES, MAX_WARM_RAM_BYTES)
}

/// Content-addressed key for an independent stage `VkShaderEXT` object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderObjectKey {
    pub stage_bits: u32,
    pub spirv_hash: u64,
    pub layout_hash: u64,
    pub device_uuid: [u8; 16],
}

impl ShaderObjectKey {
    pub fn filename(&self) -> String {
        format!(
            "{:02x}_{:016x}_{:016x}.sobj",
            self.stage_bits, self.spirv_hash, self.layout_hash
        )
    }
}

/// Outcome of looking up or creating a shader object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheHitKind {
    ExactBinary,
    DeltaBinary,
    SharedSpirv,
    CompiledFresh,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// XOR-delta encodes `payload` against `base` (truncating/zero-extending `base`).
pub fn xor_delta(payload: &[u8], base: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len());
    for (i, &b) in payload.iter().enumerate() {
        let ref_b = base.get(i).copied().unwrap_or(0);
        out.push(b ^ ref_b);
    }
    out
}

/// Encodes a `.sobj` binary record:
/// `[8B magic][1B flags (bit0=delta)][16B device_uuid][8B fnv1a checksum][4B len][payload]`.
pub fn encode_sobj(device_uuid: &[u8; 16], payload: &[u8], is_delta: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 1 + 16 + 8 + 4 + payload.len());
    out.extend_from_slice(SOBJ_MAGIC);
    out.push(u8::from(is_delta));
    out.extend_from_slice(device_uuid);
    out.extend_from_slice(&fnv1a_64(payload).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decodes and validates a `.sobj` binary record for `expected_uuid`.
/// Returns `(payload, is_delta)`.
pub fn decode_sobj(bytes: &[u8], expected_uuid: &[u8; 16]) -> Option<(Vec<u8>, bool)> {
    const HDR: usize = 8 + 1 + 16 + 8 + 4;
    if bytes.len() < HDR || &bytes[0..8] != SOBJ_MAGIC {
        return None;
    }
    let is_delta = (bytes[8] & 1) != 0;
    if &bytes[9..25] != expected_uuid {
        return None;
    }
    let expected_hash = u64::from_le_bytes(bytes[25..33].try_into().ok()?);
    let len = u32::from_le_bytes(bytes[33..37].try_into().ok()?) as usize;
    if bytes.len() != HDR + len {
        return None;
    }
    let payload = &bytes[HDR..];
    if fnv1a_64(payload) != expected_hash {
        return None;
    }
    Some((payload.to_vec(), is_delta))
}

/// Persistent `.sobj` binary & delta store with SPIR-V deduplication.
pub struct ShaderObjectStore {
    root: PathBuf,
    device_uuid: [u8; 16],
    /// Maps `(stage_bits, spirv_hash)` to an already-cached binary for shared hits.
    by_spirv: HashMap<(u32, u64), Vec<u8>>,
    pub exact_hits: u64,
    pub delta_hits: u64,
    pub shared_hits: u64,
}

impl ShaderObjectStore {
    pub fn new(root: PathBuf, device_uuid: [u8; 16]) -> Self {
        Self {
            root,
            device_uuid,
            by_spirv: HashMap::new(),
            exact_hits: 0,
            delta_hits: 0,
            shared_hits: 0,
        }
    }

    pub fn path_for(&self, key: &ShaderObjectKey) -> PathBuf {
        let shard = format!("{:02x}", (key.spirv_hash & 0xff) as u8);
        self.root.join(shard).join(key.filename())
    }

    /// Loads a cached binary (applying `base` if stored as a delta), or returns a
    /// shared in-memory hit for an identical SPIR-V payload.
    pub fn load(
        &mut self,
        key: &ShaderObjectKey,
        delta_base: Option<&[u8]>,
    ) -> Option<(Vec<u8>, CacheHitKind)> {
        if let Some(shared) = self.by_spirv.get(&(key.stage_bits, key.spirv_hash)) {
            self.shared_hits += 1;
            return Some((shared.clone(), CacheHitKind::SharedSpirv));
        }
        let path = self.path_for(key);
        let raw = std::fs::read(&path).ok()?;
        let (payload, is_delta) = decode_sobj(&raw, &self.device_uuid)?;
        let binary = if is_delta {
            let base = delta_base?;
            self.delta_hits += 1;
            xor_delta(&payload, base)
        } else {
            self.exact_hits += 1;
            payload
        };
        self.by_spirv
            .insert((key.stage_bits, key.spirv_hash), binary.clone());
        Some((
            binary,
            if is_delta {
                CacheHitKind::DeltaBinary
            } else {
                CacheHitKind::ExactBinary
            },
        ))
    }

    /// Atomically writes a compiled shader-object binary to disk (optionally
    /// delta-encoded against `delta_base`).
    pub fn store(
        &mut self,
        key: &ShaderObjectKey,
        binary: &[u8],
        delta_base: Option<&[u8]>,
    ) -> std::io::Result<()> {
        let path = self.path_for(key);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let (encoded, is_delta) = match delta_base {
            Some(base) => (xor_delta(binary, base), true),
            None => (binary.to_vec(), false),
        };
        let bytes = encode_sobj(&self.device_uuid, &encoded, is_delta);
        let tmp = path.with_extension("sobj.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, &path)?;
        self.by_spirv
            .insert((key.stage_bits, key.spirv_hash), binary.to_vec());
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

/// Dynamically loaded `VK_EXT_shader_object` device entrypoints.
pub struct ShaderObjectDispatch {
    pub create_shaders: *const c_void,
    pub destroy_shader: *const c_void,
    pub get_shader_binary_data: *const c_void,
    pub cmd_bind_shaders: *const c_void,
}

// SAFETY: Resolved Vulkan device function pointers are immutable and thread-safe.
unsafe impl Send for ShaderObjectDispatch {}
unsafe impl Sync for ShaderObjectDispatch {}

impl ShaderObjectDispatch {
    /// Resolves `VK_EXT_shader_object` device entrypoints when the extension is enabled.
    ///
    /// # Safety
    /// `device` must be a valid Vulkan device created from `instance` with
    /// `VK_EXT_shader_object` enabled.
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Option<Self> {
        let get = |name: &std::ffi::CStr| -> Option<*const c_void> {
            unsafe { instance.get_device_proc_addr(device, name.as_ptr()) }
                .map(|f| f as *const c_void)
        };
        Some(Self {
            create_shaders: get(c"vkCreateShadersEXT")?,
            destroy_shader: get(c"vkDestroyShaderEXT")?,
            get_shader_binary_data: get(c"vkGetShaderBinaryDataEXT")?,
            cmd_bind_shaders: get(c"vkCmdBindShadersEXT")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_and_warm_budget_parse_and_clamp() {
        assert_eq!(ShaderObjectPolicy::parse(None), ShaderObjectPolicy::Auto);
        assert_eq!(
            ShaderObjectPolicy::parse(Some("0")),
            ShaderObjectPolicy::Off
        );
        assert_eq!(
            ShaderObjectPolicy::parse(Some("1")),
            ShaderObjectPolicy::ForceOn
        );
        assert!(ShaderObjectPolicy::Auto.is_active(true));
        assert!(!ShaderObjectPolicy::Auto.is_active(false));
        assert!(!ShaderObjectPolicy::Off.is_active(true));

        assert!(parse_warm_objects(None));
        assert!(!parse_warm_objects(Some("off")));

        assert_eq!(warm_ram_budget(0), MIN_WARM_RAM_BYTES);
        assert_eq!(warm_ram_budget(32u64 << 30), MAX_WARM_RAM_BYTES);
        assert_eq!(warm_ram_budget(4u64 << 30), 64 << 20);
    }

    #[test]
    fn sobj_roundtrip_delta_and_corruption_rejection() {
        let uuid = [0x42u8; 16];
        let base = vec![0xAAu8; 128];
        let payload: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(3)).collect();

        let exact = encode_sobj(&uuid, &payload, false);
        let (decoded, is_delta) = decode_sobj(&exact, &uuid).unwrap();
        assert!(!is_delta);
        assert_eq!(decoded, payload);

        // Wrong UUID is rejected.
        assert!(decode_sobj(&exact, &[0x11u8; 16]).is_none());

        // Corrupted byte fails checksum.
        let mut bad = exact.clone();
        *bad.last_mut().unwrap() ^= 0xff;
        assert!(decode_sobj(&bad, &uuid).is_none());

        // Delta round-trip.
        let delta = xor_delta(&payload, &base);
        let enc_delta = encode_sobj(&uuid, &delta, true);
        let (dec_delta, is_delta) = decode_sobj(&enc_delta, &uuid).unwrap();
        assert!(is_delta);
        assert_eq!(xor_delta(&dec_delta, &base), payload);
    }
}
