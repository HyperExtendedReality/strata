//! Persistent content-addressed Texture Store kept between runs, plus CPU/GPU
//! texture conversion helpers paired with `tex_convert.slang` and `mip_gen.slang`.

use std::path::{Path, PathBuf};

/// Stable 64-bit content hash for persistent texture cache keying.
/// Its algorithm must not depend on host CPU instruction support.
pub fn hash_texture_key(format_code: u32, width: u32, height: u32, raw_bytes: &[u8]) -> u64 {
    let digest = aes_soft_digest(raw_bytes);
    let lo = digest as u64;
    let hi = (digest >> 64) as u64;
    let meta = (u64::from(format_code) << 32) ^ (u64::from(width) << 16) ^ u64::from(height);
    let mixed = lo ^ hi.rotate_left(29) ^ meta.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mixed ^ (mixed >> 33)
}

/// Header magic of entries carrying their full source identity.
const IDENTIFIED_MAGIC: &[u8; 8] = b"STRATEX2";

/// Host-independent 128-bit content digest used for cache identities.
pub fn content_digest(bytes: &[u8]) -> u128 {
    aes_soft_digest(bytes)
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
        // A length check alone cannot detect a truncated-and-replaced or modified
        // entry of the same size. Old headerless entries are deliberately misses.
        let decoded = std::fs::read(self.path_for(key)).ok().and_then(|bytes| {
            const HEADER: usize = 40;
            if bytes.len() < HEADER || &bytes[..8] != b"STRATEX1" {
                return None;
            }
            let stored_key = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
            let length = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
            let digest = u128::from_le_bytes(bytes[24..40].try_into().ok()?);
            let payload = &bytes[HEADER..];
            if stored_key != key
                || u64::try_from(payload.len()).ok()? != length
                || aes_soft_digest(payload) != digest
            {
                return None;
            }
            Some(payload.to_vec())
        });
        if decoded.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        decoded
    }

    /// Read a cache entry only when its declared and actual payload sizes match
    /// the surface being restored. This bounds reads of damaged cache files.
    pub fn get_sized(&mut self, key: u64, expected: usize) -> Option<Vec<u8>> {
        use std::io::Read;

        let decoded = (|| {
            let mut file = std::fs::File::open(self.path_for(key)).ok()?;
            let mut header = [0u8; 40];
            file.read_exact(&mut header).ok()?;
            if &header[..8] != b"STRATEX1"
                || u64::from_le_bytes(header[8..16].try_into().ok()?) != key
                || u64::from_le_bytes(header[16..24].try_into().ok()?)
                    != u64::try_from(expected).ok()?
            {
                return None;
            }
            let digest = u128::from_le_bytes(header[24..40].try_into().ok()?);
            let mut payload = Vec::new();
            file.by_ref()
                .take(u64::try_from(expected).ok()?.checked_add(1)?)
                .read_to_end(&mut payload)
                .ok()?;
            if payload.len() != expected || aes_soft_digest(&payload) != digest {
                return None;
            }
            Some(payload)
        })();
        if decoded.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        decoded
    }

    /// Persist a self-validating texture entry via a unique temporary file.
    pub fn put(&self, key: u64, data: &[u8]) -> std::io::Result<()> {
        let mut header = Vec::with_capacity(40);
        header.extend_from_slice(b"STRATEX1");
        header.extend_from_slice(&key.to_le_bytes());
        header.extend_from_slice(&(data.len() as u64).to_le_bytes());
        header.extend_from_slice(&aes_soft_digest(data).to_le_bytes());
        self.write_entry(key, &header, data)
    }

    /// Write `header` then `data` to a unique temporary file and rename it
    /// over the entry, removing the temporary file on failure.
    fn write_entry(&self, key: u64, header: &[u8], data: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        let final_path = self.path_for(key);
        let tmp_path = self.root.join(format!(
            "{key:016x}.{}.{}.tmp",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let result = (|| {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(header)?;
            file.write_all(data)?;
            drop(file);
            std::fs::rename(&tmp_path, final_path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        result
    }

    /// Read an entry written by [`Self::put_identified`]: the stored identity
    /// must equal `identity` byte for byte (so a 64-bit key collision is a
    /// miss, not a wrong texture) and the payload must be `expected` bytes
    /// with a matching digest. Reads are bounded by the expected sizes.
    pub fn get_identified(
        &mut self,
        key: u64,
        identity: &[u8],
        expected: usize,
    ) -> Option<Vec<u8>> {
        use std::io::Read;

        let decoded = (|| {
            let mut file = std::fs::File::open(self.path_for(key)).ok()?;
            let mut header = [0u8; 20];
            file.read_exact(&mut header).ok()?;
            if &header[..8] != IDENTIFIED_MAGIC
                || u64::from_le_bytes(header[8..16].try_into().ok()?) != key
                || u32::from_le_bytes(header[16..20].try_into().ok()?) as usize != identity.len()
            {
                return None;
            }
            let mut stored_identity = vec![0u8; identity.len()];
            file.read_exact(&mut stored_identity).ok()?;
            if stored_identity != identity {
                return None;
            }
            let mut sizes = [0u8; 24];
            file.read_exact(&mut sizes).ok()?;
            if u64::from_le_bytes(sizes[..8].try_into().ok()?) != u64::try_from(expected).ok()? {
                return None;
            }
            let digest = u128::from_le_bytes(sizes[8..24].try_into().ok()?);
            let mut payload = Vec::new();
            file.by_ref()
                .take(u64::try_from(expected).ok()?.checked_add(1)?)
                .read_to_end(&mut payload)
                .ok()?;
            if payload.len() != expected || aes_soft_digest(&payload) != digest {
                return None;
            }
            Some(payload)
        })();
        if decoded.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        decoded
    }

    /// Persist `data` with its full source identity (see [`Self::get_identified`]).
    pub fn put_identified(&self, key: u64, identity: &[u8], data: &[u8]) -> std::io::Result<()> {
        let identity_len = u32::try_from(identity.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "identity too long")
        })?;
        let mut header = Vec::with_capacity(20 + identity.len() + 24);
        header.extend_from_slice(IDENTIFIED_MAGIC);
        header.extend_from_slice(&key.to_le_bytes());
        header.extend_from_slice(&identity_len.to_le_bytes());
        header.extend_from_slice(identity);
        header.extend_from_slice(&(data.len() as u64).to_le_bytes());
        header.extend_from_slice(&aes_soft_digest(data).to_le_bytes());
        self.write_entry(key, &header, data)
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
    fn corrupt_and_legacy_entries_are_misses() {
        let dir =
            std::env::temp_dir().join(format!("strata_texstore_corrupt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = TextureStore::open(&dir).unwrap();
        store.put(42, &[1, 2, 3, 4]).unwrap();
        let path = store.path_for(42);
        let mut entry = std::fs::read(&path).unwrap();
        *entry.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &entry).unwrap();
        assert_eq!(store.get(42), None);
        std::fs::write(&path, [1, 2, 3, 4]).unwrap();
        assert_eq!(store.get(42), None);
        assert_eq!(store.misses, 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sized_read_rejects_wrong_lengths_and_trailing_data() {
        use std::io::Write;
        let dir =
            std::env::temp_dir().join(format!("strata_texstore_sized_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = TextureStore::open(&dir).unwrap();
        store.put(7, &[1, 2, 3, 4]).unwrap();
        assert_eq!(store.get_sized(7, 4).as_deref(), Some(&[1, 2, 3, 4][..]));
        assert_eq!(store.get_sized(7, 3), None);
        std::fs::OpenOptions::new()
            .append(true)
            .open(store.path_for(7))
            .unwrap()
            .write_all(&[0])
            .unwrap();
        assert_eq!(store.get_sized(7, 4), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn identified_entries_reject_collisions_corruption_and_legacy_format() {
        let dir =
            std::env::temp_dir().join(format!("strata_texstore_ident_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = TextureStore::open(&dir).unwrap();
        store.put_identified(9, b"layout-a", &[1, 2, 3, 4]).unwrap();
        assert_eq!(
            store.get_identified(9, b"layout-a", 4).as_deref(),
            Some(&[1, 2, 3, 4][..])
        );
        // Same key, different identity (a key collision) is a miss.
        assert_eq!(store.get_identified(9, b"layout-b", 4), None);
        assert_eq!(store.get_identified(9, b"layout-aa", 4), None);
        assert_eq!(store.get_identified(9, b"layout-a", 5), None);
        // Corrupt payload byte.
        let path = store.path_for(9);
        let mut entry = std::fs::read(&path).unwrap();
        *entry.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &entry).unwrap();
        assert_eq!(store.get_identified(9, b"layout-a", 4), None);
        // Truncated entry.
        std::fs::write(&path, &entry[..entry.len() - 2]).unwrap();
        assert_eq!(store.get_identified(9, b"layout-a", 4), None);
        // Legacy STRATEX1 entries are misses for identified reads.
        store.put(9, &[1, 2, 3, 4]).unwrap();
        assert_eq!(store.get_identified(9, b"layout-a", 4), None);
        assert!(
            !std::fs::read_dir(&dir).unwrap().any(|e| e
                .unwrap()
                .path()
                .extension()
                .is_some_and(|x| x == "tmp"))
        );
        let _ = std::fs::remove_dir_all(dir);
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
    let mut state = _mm_set_epi64x(0x243f_6a88_85a3_08d3_u64 as i64, (data.len() as u64) as i64);
    let key = _mm_set_epi64x(
        0x9e37_79b9_7f4a_7c15_u64 as i64,
        0xbf58_476d_1ce4_e5b9_u64 as i64,
    );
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
