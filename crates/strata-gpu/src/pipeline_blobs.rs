//! Compiled pipelines kept on disk, one driver blob each.
//!
//! The driver cache (`driver.bin`) is written whole at every checkpoint:
//! 125 MB in run G140, serialized by the driver while it compiled, and a
//! run killed between checkpoints lost all it had compiled since. Here each
//! pipeline is made through a `VkPipelineCache` of its own, loaded from
//! `blobs/<first two hex digits>/<the rest>` when it is there and written
//! once (temporary name, then renamed) when it is not: nothing written is
//! written again, and a pipeline made is kept the moment it is made.
//!
//! - An entry is a header of ours (tag, the blob's length, an FNV-1a hash
//!   of it) and the driver's data. A short entry, another tag or a hash
//!   that does not match is taken as absent and written again.
//! - On by default only where this cache version has no `driver.bin` yet
//!   (a new compiler version or adapter), so a warm driver cache is never
//!   thrown away; `STRATA_PIPELINE_BLOBS=1` forces it on, `=0` off. While on,
//!   `driver.bin` is neither filled nor written.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

static DIR: RwLock<Option<PathBuf>> = RwLock::new(None);
const TAG: u32 = 0x4c42_5453; // "STBL"
const HEADER: usize = 4 + 8 + 8;

/// Blobs read back and used, and blobs written.
pub static HITS: AtomicU64 = AtomicU64::new(0);
pub static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Whether blobs are used for a cache directory, given whether its
/// `driver.bin` was loaded and the `STRATA_PIPELINE_BLOBS` value.
pub fn wanted(driver_cache_loaded: bool, env: Option<&str>) -> bool {
    match env.map(str::trim) {
        Some("1") | Some("on") => true,
        Some("0") | Some("off") => false,
        _ => !driver_cache_loaded,
    }
}

/// Turns blobs on under `directory` when [`wanted`]; whether they are.
pub fn enable(directory: &Path, driver_cache_loaded: bool) -> bool {
    let env = crate::envx::var("STRATA_PIPELINE_BLOBS").ok();
    let on = wanted(driver_cache_loaded, env.as_deref());
    *DIR.write().unwrap_or_else(|e| e.into_inner()) = on.then(|| directory.join("blobs"));
    on
}

/// Whether pipelines are made through blobs.
pub fn active() -> bool {
    DIR.read().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// FNV-1a 64 (stable across builds, unlike the standard hasher).
pub fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A blob key from the words describing a pipeline.
pub fn key_of(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut bytes = Vec::new();
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    fnv(&bytes)
}

fn path_in(dir: &Path, key: u64) -> PathBuf {
    let hex = format!("{key:016x}");
    dir.join(&hex[..2]).join(&hex[2..])
}

/// An entry for `blob`.
pub fn encode(blob: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + blob.len());
    out.extend_from_slice(&TAG.to_le_bytes());
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&fnv(blob).to_le_bytes());
    out.extend_from_slice(blob);
    out
}

/// The blob in a whole, undamaged entry.
pub fn decode(entry: &[u8]) -> Option<&[u8]> {
    if entry.len() < HEADER || entry[..4] != TAG.to_le_bytes() {
        return None;
    }
    let len = u64::from_le_bytes(entry[4..12].try_into().ok()?) as usize;
    let hash = u64::from_le_bytes(entry[12..20].try_into().ok()?);
    let blob = entry.get(HEADER..HEADER + len)?;
    (entry.len() == HEADER + len && fnv(blob) == hash).then_some(blob)
}

/// One pipeline's own cache while it is made.
pub struct BlobCache {
    pub cache: vk::PipelineCache,
    path: PathBuf,
    hit: bool,
}

/// The cache to make pipeline `key` through, or `None` while blobs are
/// off (then the shared driver cache is used).
pub fn open(device: &ash::Device, key: u64) -> Option<BlobCache> {
    let path = path_in(DIR.read().unwrap_or_else(|e| e.into_inner()).as_ref()?, key);
    let entry = std::fs::read(&path).ok();
    let blob = entry.as_deref().and_then(decode);
    let make = |data: &[u8]| {
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(data);
        // SAFETY: `device` is live; the data is only read.
        unsafe { device.create_pipeline_cache(&ci, None) }.ok()
    };
    let (cache, hit) = match blob.and_then(|b| make(b)) {
        Some(c) => (c, true),
        None => (make(&[])?, false),
    };
    Some(BlobCache { cache, path, hit })
}

impl BlobCache {
    /// Writes the blob when the pipeline was made and none was on disk,
    /// then frees the cache.
    pub fn finish(self, device: &ash::Device, made: bool) {
        if self.hit {
            HITS.fetch_add(1, Ordering::Relaxed);
        } else if made {
            // SAFETY: the cache is ours and no longer used by a creation.
            if let Ok(data) = unsafe { device.get_pipeline_cache_data(self.cache) }
                && !data.is_empty()
                && write_entry(&self.path, &encode(&data)).is_ok()
            {
                WRITTEN.fetch_add(1, Ordering::Relaxed);
            }
        }
        // SAFETY: as above.
        unsafe { device.destroy_pipeline_cache(self.cache, None) };
    }
}

fn write_entry(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "tmp{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
    }
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip_and_damage_is_absent() {
        let e = encode(b"driver bytes");
        assert_eq!(decode(&e), Some(&b"driver bytes"[..]));
        assert_eq!(decode(&e[..e.len() - 1]), None);
        let mut bad = e.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(decode(&bad), None);
        assert_eq!(decode(b"STB"), None);
    }

    #[test]
    fn blobs_stay_off_where_a_driver_cache_is_warm() {
        assert!(!wanted(true, None));
        assert!(wanted(false, None));
        assert!(wanted(true, Some("1")));
        assert!(!wanted(false, Some("0")));
    }

    #[test]
    fn keys_are_stable_and_paths_sharded() {
        assert_eq!(fnv(b""), 0xcbf2_9ce4_8422_2325);
        assert_ne!(key_of([1, 2]), key_of([2, 1]));
        let p = path_in(Path::new("b"), 0xab12_3456_789a_bcde);
        assert_eq!(p, Path::new("b").join("ab").join("123456789abcde"));
    }

    #[test]
    fn written_entries_are_whole() {
        let dir = std::env::temp_dir().join(format!("strata-blobs-{}", std::process::id()));
        let path = path_in(&dir, 0x1234);
        write_entry(&path, &encode(b"xyz")).unwrap();
        assert_eq!(decode(&std::fs::read(&path).unwrap()), Some(&b"xyz"[..]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Measures blob misses against hits on the host's GPU with real title
/// compute programs (recipe `.json` files, comma-separated, in
/// `STRATA_BLOB_BENCH`):
/// `cargo test -p strata-gpu --lib blob_bench -- --ignored --nocapture`.
#[cfg(test)]
mod bench {
    #[test]
    #[ignore]
    fn blob_bench() {
        let Ok(list) = std::env::var("STRATA_BLOB_BENCH") else {
            return;
        };
        let programs: Vec<(Vec<u32>, Option<u32>)> = list
            .split(',')
            .filter_map(|p| {
                let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
                let c = v.get("Compute")?;
                let code = c
                    .get("code")?
                    .as_array()?
                    .iter()
                    .map(|w| w.as_u64().map(|w| w as u32))
                    .collect::<Option<Vec<u32>>>()?;
                let sub = c.get("subgroup").and_then(|s| s.as_u64()).map(|s| s as u32);
                Some((code, sub))
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("strata-blob-bench-{}", std::process::id()));
        assert!(super::enable(&dir, false));
        let mut times = [Vec::new(), Vec::new()];
        for (pass, t) in times.iter_mut().enumerate() {
            let runner = crate::runner::ComputeRunner::new().expect("Vulkan device");
            let make = |(code, sub): &(Vec<u32>, Option<u32>)| {
                let start = std::time::Instant::now();
                let made = runner.pipeline_for_now(code, *sub).is_ok();
                (start.elapsed().as_secs_f64() * 1000.0, made)
            };
            // `STRATA_BLOB_BENCH_TOGETHER=1`: each on its own thread at once,
            // as the precompile workers do.
            if std::env::var_os("STRATA_BLOB_BENCH_TOGETHER").is_some() {
                std::thread::scope(|s| {
                    let running: Vec<_> = programs.iter().map(|p| s.spawn(|| make(p))).collect();
                    t.extend(running.into_iter().map(|r| r.join().unwrap()));
                });
            } else {
                t.extend(programs.iter().map(make));
            }
            eprintln!(
                "blob bench pass {pass} ({}): {:?}",
                if pass == 0 {
                    "miss: compiled, blob written"
                } else {
                    "hit: fresh device, blob read"
                },
                t
            );
        }
        eprintln!(
            "blob bench: written {}, hits {}",
            super::WRITTEN.load(std::sync::atomic::Ordering::Relaxed),
            super::HITS.load(std::sync::atomic::Ordering::Relaxed)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
