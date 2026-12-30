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
const INDEX_ENTRY_BYTES: usize = 24;

type PackIndex = strata_shader::fast_hash::HashMap<u64, (u64, u32)>;

static PACK_INDEX: RwLock<Option<PackIndex>> = RwLock::new(None);
static PACK_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);
static WRITER_TX: RwLock<Option<std::sync::mpsc::SyncSender<WriteJob>>> = RwLock::new(None);
static WRITER_FLUSH: std::sync::Mutex<
    Option<std::sync::mpsc::Sender<std::sync::mpsc::Sender<()>>>,
> = std::sync::Mutex::new(None);

enum WriteJob {
    Pack {
        dir: PathBuf,
        key: u64,
        encoded: Vec<u8>,
    },
    Loose {
        path: PathBuf,
        encoded: Vec<u8>,
    },
}

/// Whether newly compiled pipeline blobs append into the 2-file packfile
/// (`blobs.data` + `blobs.index`) instead of loose per-pipeline files
/// (`STRATA_PIPELINE_PACK`, default on; `0` uses loose files).
pub fn pack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::envx::var("STRATA_PIPELINE_PACK").is_ok_and(|v| v.trim() == "0"))
}

fn fnv32(bytes: &[u8]) -> u32 {
    let h = fnv(bytes);
    ((h >> 32) ^ h) as u32
}

fn encode_index_entry(key: u64, offset: u64, len: u32, check: u32) -> [u8; INDEX_ENTRY_BYTES] {
    let mut out = [0u8; INDEX_ENTRY_BYTES];
    out[0..8].copy_from_slice(&key.to_le_bytes());
    out[8..16].copy_from_slice(&offset.to_le_bytes());
    out[16..20].copy_from_slice(&len.to_le_bytes());
    out[20..24].copy_from_slice(&check.to_le_bytes());
    out
}

fn decode_index_entry(bytes: &[u8]) -> Option<(u64, u64, u32, u32)> {
    if bytes.len() != INDEX_ENTRY_BYTES {
        return None;
    }
    let key = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
    let offset = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let len = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
    let check = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
    Some((key, offset, len, check))
}

fn load_pack_index(dir: &Path) -> PackIndex {
    let mut index = PackIndex::default();
    let idx_path = dir.join("blobs.index");
    let data_len = dir.join("blobs.data").metadata().map_or(0, |m| m.len());
    let Ok(bytes) = std::fs::read(idx_path) else {
        return index;
    };
    for chunk in bytes.chunks_exact(INDEX_ENTRY_BYTES) {
        if let Some((key, offset, len, check)) = decode_index_entry(chunk)
            && offset
                .checked_add(u64::from(len))
                .is_some_and(|end| end <= data_len)
            && check == fnv32(&chunk[..20])
        {
            index.insert(key, (offset, len));
        }
    }
    index
}

fn read_pack_entry(dir: &Path, offset: u64, len: u32) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(dir.join("blobs.data")).ok()?;
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = vec![0u8; len as usize];
    f.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn append_pack_entry(dir: &Path, key: u64, encoded: &[u8]) -> std::io::Result<(u64, u32)> {
    use std::io::{Seek, SeekFrom};
    std::fs::create_dir_all(dir)?;
    let mut data_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("blobs.data"))?;
    let offset = data_file.seek(SeekFrom::End(0))?;
    data_file.write_all(encoded)?;
    data_file.flush()?;
    let len = u32::try_from(encoded.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "blob too large"))?;
    let mut entry = encode_index_entry(key, offset, len, 0);
    let check = fnv32(&entry[..20]);
    entry[20..24].copy_from_slice(&check.to_le_bytes());
    let mut idx_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("blobs.index"))?;
    idx_file.write_all(&entry)?;
    idx_file.flush()?;
    Ok((offset, len))
}

fn ensure_writer() {
    if WRITER_TX
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        return;
    }
    let mut tx_slot = WRITER_TX.write().unwrap_or_else(|e| e.into_inner());
    if tx_slot.is_some() {
        return;
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<WriteJob>(512);
    let (flush_tx, flush_rx) = std::sync::mpsc::channel::<std::sync::mpsc::Sender<()>>();
    let spawned = std::thread::Builder::new()
        .name("strata-blob-writer".into())
        .spawn(move || {
            let drain_job = |job: WriteJob| match job {
                WriteJob::Pack { dir, key, encoded } => {
                    if let Ok((offset, len)) = append_pack_entry(&dir, key, &encoded) {
                        PACK_INDEX
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .get_or_insert_with(PackIndex::default)
                            .insert(key, (offset, len));
                        WRITTEN.fetch_add(1, Ordering::Relaxed);
                    }
                }
                WriteJob::Loose { path, encoded } => {
                    if write_entry(&path, &encoded).is_ok() {
                        WRITTEN.fetch_add(1, Ordering::Relaxed);
                    }
                }
            };
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                    Ok(job) => drain_job(job),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        while let Ok(done) = flush_rx.try_recv() {
                            while let Ok(job) = rx.try_recv() {
                                drain_job(job);
                            }
                            let _ = done.send(());
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        while let Ok(done) = flush_rx.try_recv() {
                            let _ = done.send(());
                        }
                        break;
                    }
                }
            }
        });
    if spawned.is_ok() {
        *tx_slot = Some(tx);
        *WRITER_FLUSH.lock().unwrap_or_else(|e| e.into_inner()) = Some(flush_tx);
    }
}

/// Waits for all queued async pipeline blob writes to reach disk.
pub fn flush() {
    let flush_tx = WRITER_FLUSH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(flush_tx) = flush_tx else {
        return;
    };
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    if flush_tx.send(done_tx).is_ok() {
        let _ = done_rx.recv_timeout(std::time::Duration::from_secs(5));
    }
}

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
    let blobs_dir = directory.join("blobs");
    if on {
        let idx = load_pack_index(&blobs_dir);
        *PACK_INDEX.write().unwrap_or_else(|e| e.into_inner()) = Some(idx);
        *PACK_DIR.write().unwrap_or_else(|e| e.into_inner()) = Some(blobs_dir.clone());
        ensure_writer();
    } else {
        *PACK_DIR.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
    *DIR.write().unwrap_or_else(|e| e.into_inner()) = on.then_some(blobs_dir);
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
    dir: PathBuf,
    key: u64,
    path: PathBuf,
    hit: bool,
}

/// The cache to make pipeline `key` through, or `None` while blobs are
/// off (then the shared driver cache is used).
pub fn open(device: &ash::Device, key: u64) -> Option<BlobCache> {
    let dir = DIR.read().unwrap_or_else(|e| e.into_inner()).clone()?;
    let path = path_in(&dir, key);
    let pack_hit = {
        let idx = PACK_INDEX.read().unwrap_or_else(|e| e.into_inner());
        idx.as_ref().and_then(|m| m.get(&key).copied())
    };
    let entry = pack_hit
        .and_then(|(off, len)| read_pack_entry(&dir, off, len))
        .filter(|e| decode(e).is_some())
        .or_else(|| std::fs::read(&path).ok());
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
    Some(BlobCache {
        cache,
        dir,
        key,
        path,
        hit,
    })
}

impl BlobCache {
    /// Queues the blob write asynchronously when the pipeline was made and none
    /// was on disk, then frees the cache immediately on the compile thread.
    pub fn finish(self, device: &ash::Device, made: bool) {
        if self.hit {
            HITS.fetch_add(1, Ordering::Relaxed);
        } else if made {
            // SAFETY: the cache is ours and no longer used by a creation.
            if let Ok(data) = unsafe { device.get_pipeline_cache_data(self.cache) }
                && !data.is_empty()
            {
                let encoded = encode(&data);
                let job = if pack_enabled() {
                    WriteJob::Pack {
                        dir: self.dir.clone(),
                        key: self.key,
                        encoded,
                    }
                } else {
                    WriteJob::Loose {
                        path: self.path.clone(),
                        encoded,
                    }
                };
                ensure_writer();
                let sent = WRITER_TX
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|tx| match tx.try_send(job) {
                        Ok(()) => true,
                        Err(std::sync::mpsc::TrySendError::Full(j))
                        | Err(std::sync::mpsc::TrySendError::Disconnected(j)) => {
                            match j {
                                WriteJob::Pack { dir, key, encoded } => {
                                    if let Ok((offset, len)) =
                                        append_pack_entry(&dir, key, &encoded)
                                    {
                                        PACK_INDEX
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .get_or_insert_with(PackIndex::default)
                                            .insert(key, (offset, len));
                                        WRITTEN.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                WriteJob::Loose { path, encoded } => {
                                    if write_entry(&path, &encoded).is_ok() {
                                        WRITTEN.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            true
                        }
                    });
                if !sent {
                    if write_entry(&self.path, &encode(&data)).is_ok() {
                        WRITTEN.fetch_add(1, Ordering::Relaxed);
                    }
                }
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

    #[test]
    fn packfile_round_trips_rejects_corruption_and_falls_back_to_loose() {
        let dir = std::env::temp_dir().join(format!("strata-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let key1 = 0xfeed_face_0001u64;
        let key2 = 0xfeed_face_0002u64;
        let (off1, len1) = append_pack_entry(&dir, key1, &encode(b"alpha-blob")).unwrap();
        let (_off2, _len2) = append_pack_entry(&dir, key2, &encode(b"beta-blob")).unwrap();
        let loaded = load_pack_index(&dir);
        assert_eq!(loaded.get(&key1), Some(&(off1, len1)));
        assert!(loaded.contains_key(&key2));
        let raw1 = read_pack_entry(&dir, off1, len1).unwrap();
        assert_eq!(decode(&raw1), Some(&b"alpha-blob"[..]));

        // Corrupt the index file checksum on the first entry: reload rejects it.
        let idx_path = dir.join("blobs.index");
        let mut idx_bytes = std::fs::read(&idx_path).unwrap();
        idx_bytes[23] ^= 0xff;
        std::fs::write(&idx_path, &idx_bytes).unwrap();
        let reloaded = load_pack_index(&dir);
        assert!(!reloaded.contains_key(&key1));
        assert!(reloaded.contains_key(&key2));

        // Loose file fallback still decodes when not present in pack index.
        let loose = path_in(&dir, key1);
        write_entry(&loose, &encode(b"loose-fallback")).unwrap();
        assert_eq!(
            decode(&std::fs::read(&loose).unwrap()),
            Some(&b"loose-fallback"[..])
        );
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
