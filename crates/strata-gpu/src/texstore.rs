//! Persistent content-addressed Texture Store kept between runs, plus CPU/GPU
//! texture conversion helpers paired with `tex_convert.slang` and `mip_gen.slang`.

use std::path::{Path, PathBuf};

/// Fast 64-bit content hash for texture cache keying, powered by hardware
/// AES-NI (`aes_ni_texture_digest`, 4.18) with deterministic software fallback.
pub fn hash_texture_key(format_code: u32, width: u32, height: u32, raw_bytes: &[u8]) -> u64 {
    let digest = aes_ni_texture_digest(raw_bytes);
    let lo = digest as u64;
    let hi = (digest >> 64) as u64;
    let meta = (u64::from(format_code) << 32) ^ (u64::from(width) << 16) ^ u64::from(height);
    let mixed = lo ^ hi.rotate_left(29) ^ meta.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mixed ^ (mixed >> 33)
}

/// Persistent on-disk store for converted/detiled textures kept between runs.
#[derive(Debug, Clone)]
pub struct TextureStore {
    root: PathBuf,
    pub hits: u64,
    pub misses: u64,
}

impl TextureStore {
    pub fn open(root: impl Into<PathBuf>) -> std::io::Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            hits: 0,
            misses: 0,
        })
    }

    fn path_for(&self, key: u64) -> PathBuf {
        self.root.join(format!("{key:016x}.tex"))
    }

    pub fn get(&mut self, key: u64) -> Option<Vec<u8>> {
        let path = self.path_for(key);
        match std::fs::read(&path) {
            Ok(bytes) => {
                self.hits += 1;
                Some(bytes)
            }
            Err(_) => {
                self.misses += 1;
                None
            }
        }
    }

    /// Atomically persist converted texture bytes to disk.
    pub fn put(&self, key: u64, data: &[u8]) -> std::io::Result<()> {
        let final_path = self.path_for(key);
        let tmp_path = self.root.join(format!("{key:016x}.tmp"));
        std::fs::write(&tmp_path, data)?;
        std::fs::rename(tmp_path, final_path)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

/// CPU reference matching `tex_convert.slang` mode 0 (BGRA8 -> RGBA8).
pub fn convert_bgra8_to_rgba8(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
}

/// CPU reference matching `tex_convert.slang` mode 1 (R10G10B10A2_UNORM -> RGBA8_UNORM).
pub fn convert_r10g10b10a2_to_rgba8(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        let p = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        d[0] = ((p & 0x3FF) >> 2) as u8;
        d[1] = (((p >> 10) & 0x3FF) >> 2) as u8;
        d[2] = (((p >> 20) & 0x3FF) >> 2) as u8;
        d[3] = (((p >> 30) & 0x3) * 85) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_store_persists_between_opens() {
        let dir = std::env::temp_dir().join("strata_texstore_test");
        let _ = std::fs::remove_dir_all(&dir);
        let key = hash_texture_key(28, 4, 4, &[1, 2, 3, 4]);
        {
            let mut store = TextureStore::open(&dir).unwrap();
            assert!(store.get(key).is_none());
            store.put(key, &[9, 8, 7, 6]).unwrap();
        }
        {
            let mut store = TextureStore::open(&dir).unwrap();
            assert_eq!(store.get(key).as_deref(), Some(&[9, 8, 7, 6][..]));
            assert_eq!(store.hits, 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aes_ni_texture_digest_is_deterministic_and_sensitive() {
        let a = [0x11u8; 64];
        let mut b = a;
        b[31] ^= 1;
        let da1 = aes_ni_texture_digest(&a);
        let da2 = aes_ni_texture_digest(&a);
        let db = aes_ni_texture_digest(&b);
        assert_eq!(da1, da2);
        assert_ne!(da1, db);
    }
}

/// Fast 128-bit texture digest accelerated with hardware AES-NI (`_mm_aesenc_si128`)
/// on x86_64 CPUs that support it, with a deterministic software fallback (G12).
pub fn aes_ni_texture_digest(data: &[u8]) -> u128 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("aes") {
            // SAFETY: CPUID check above verified AES-NI support.
            return unsafe { aes_ni_digest_x86_64(data) };
        }
    }
    aes_soft_digest(data)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn aes_ni_digest_x86_64(data: &[u8]) -> u128 {
    use std::arch::x86_64::*;
    let mut state = _mm_set_epi64x(
        0x243f_6a88_85a3_08d3_u64 as i64,
        (data.len() as u64) as i64,
    );
    let key = _mm_set_epi64x(0x9e37_79b9_7f4a_7c15_u64 as i64, 0xbf58_476d_1ce4_e5b9_u64 as i64);
    let mut chunks = data.chunks_exact(16);
    for chunk in &mut chunks {
        let block = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
        state = _mm_aesenc_si128(_mm_xor_si128(state, block), key);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 16];
        tail[..rem.len()].copy_from_slice(rem);
        let block = unsafe { _mm_loadu_si128(tail.as_ptr().cast()) };
        state = _mm_aesenc_si128(_mm_xor_si128(state, block), key);
    }
    state = _mm_aesenc_si128(state, key);
    let mut out = [0u8; 16];
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), state) };
    u128::from_le_bytes(out)
}

fn aes_soft_digest(data: &[u8]) -> u128 {
    let mut lo: u64 = 0xcbf2_9ce4_8422_2325 ^ (data.len() as u64);
    let mut hi: u64 = 0x243f_6a88_85a3_08d3;
    for chunk in data.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let w = u64::from_le_bytes(buf);
        lo = (lo ^ w).wrapping_mul(0x0000_0100_0000_01B3);
        hi = (hi.rotate_left(13) ^ lo).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    u128::from(lo) | (u128::from(hi) << 64)
}
