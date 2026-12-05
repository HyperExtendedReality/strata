//! Predictive scene-order pipeline forecasting, runtime PSO blacklist,
//! giant-shader loading-screen deferral, async pipeline cache writer (G9),
//! and pipeline book preservation across translator updates (G10).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

/// Records scene-order PSO encounter sequences and forecasts upcoming PSO
/// hashes to pre-compile ahead of draws (G9).
#[derive(Debug, Default)]
pub struct PipelineForecaster {
    /// `current_pso_hash -> list of successor PSO hashes seen in order`
    transitions: HashMap<u64, Vec<u64>>,
    last_pso: Option<u64>,
    max_predictions_per_pso: usize,
}

impl PipelineForecaster {
    pub fn new(max_predictions_per_pso: usize) -> Self {
        Self {
            transitions: HashMap::new(),
            last_pso: None,
            max_predictions_per_pso: max_predictions_per_pso.max(1),
        }
    }

    /// Record that `pso_hash` was bound/used in the current scene.
    pub fn observe(&mut self, pso_hash: u64) {
        if let Some(prev) = self.last_pso {
            if prev != pso_hash {
                let nexts = self.transitions.entry(prev).or_default();
                if !nexts.contains(&pso_hash) && nexts.len() < self.max_predictions_per_pso {
                    nexts.push(pso_hash);
                }
            }
        }
        self.last_pso = Some(pso_hash);
    }

    /// Predict the next PSO hashes likely to be needed after `pso_hash`.
    pub fn predict_next(&self, pso_hash: u64) -> &[u64] {
        self.transitions
            .get(&pso_hash)
            .map_or(&[], Vec::as_slice)
    }
}

/// Persistent runtime blacklist of refused or hung PSO hashes (G9).
#[derive(Debug, Default)]
pub struct PipelineBlacklist {
    blocked: HashSet<u64>,
}

impl PipelineBlacklist {
    pub fn load(path: &Path) -> Self {
        let mut blocked = HashSet::new();
        if let Ok(text) = std::fs::read_to_string(path) {
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(hex) = trimmed.strip_prefix("0x").or(Some(trimmed)) {
                    if let Ok(v) = u64::from_str_radix(hex, 16) {
                        blocked.insert(v);
                    }
                }
            }
        }
        Self { blocked }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut hashes: Vec<u64> = self.blocked.iter().copied().collect();
        hashes.sort_unstable();
        let body = hashes
            .into_iter()
            .map(|h| format!("0x{h:016x}\n"))
            .collect::<String>();
        crate::present::write_atomic(path, body.as_bytes())
    }

    pub fn blacklist(&mut self, pso_hash: u64) {
        self.blocked.insert(pso_hash);
    }

    pub fn is_blacklisted(&self, pso_hash: u64) -> bool {
        self.blocked.contains(&pso_hash)
    }
}

/// Defers giant shader compiles during active gameplay to loading screens,
/// with bounded eager queuing (`STRATA_PIPELINE_EAGER`) (G9).
#[derive(Debug)]
pub struct GiantShaderDeferrer {
    pub giant_byte_threshold: usize,
    pub max_eager_queue: usize,
    deferred_giants: VecDeque<u64>,
    eager_queue: VecDeque<u64>,
}

impl GiantShaderDeferrer {
    pub fn new(giant_byte_threshold: usize, max_eager_queue: usize) -> Self {
        Self {
            giant_byte_threshold: giant_byte_threshold.max(1024),
            max_eager_queue: max_eager_queue.max(1),
            deferred_giants: VecDeque::new(),
            eager_queue: VecDeque::new(),
        }
    }

    /// Returns `true` if `pso_hash` should be compiled now, or `false` if it was
    /// deferred to the next loading screen because it exceeds `giant_byte_threshold`
    /// while `in_loading_screen == false`.
    pub fn submit(&mut self, pso_hash: u64, shader_bytes: usize, in_loading_screen: bool) -> bool {
        if shader_bytes >= self.giant_byte_threshold && !in_loading_screen {
            self.deferred_giants.push_back(pso_hash);
            return false;
        }
        if self.eager_queue.len() < self.max_eager_queue {
            self.eager_queue.push_back(pso_hash);
        }
        true
    }

    /// Drain deferred giant PSOs when entering a loading screen.
    pub fn drain_deferred_for_loading_screen(&mut self) -> Vec<u64> {
        self.deferred_giants.drain(..).collect()
    }

    pub fn deferred_count(&self) -> usize {
        self.deferred_giants.len()
    }
}

/// Non-blocking async pipeline cache writer that queues disk writes during play (G9).
#[derive(Debug, Default)]
pub struct AsyncPipelineCacheWriter {
    pending: VecDeque<(PathBuf, Vec<u8>)>,
}

impl AsyncPipelineCacheWriter {
    pub fn enqueue(&mut self, path: PathBuf, blob: Vec<u8>) {
        if !blob.is_empty() {
            self.pending.push_back((path, blob));
        }
    }

    pub fn pending_writes(&self) -> usize {
        self.pending.len()
    }

    /// Flush all queued blobs atomically (intended to be called from a background I/O thread).
    pub fn flush_all(&mut self) -> std::io::Result<usize> {
        let mut written = 0usize;
        while let Some((path, blob)) = self.pending.pop_front() {
            crate::present::write_atomic(&path, &blob)?;
            written += 1;
        }
        Ok(written)
    }
}

/// Preserves the title pipeline book across translator version bumps while
/// auto-purging incompatible binary shader/pipeline caches (G10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineBookStatus {
    pub translator_version_changed: bool,
    pub purged_binary_caches: usize,
    pub book_preserved: bool,
}

/// Checks `version_file` against `current_translator_version`. If the version
/// changed, removes binary cache files in `binary_cache_dir` while leaving
/// `pipeline_book_path` intact.
pub fn preserve_pipeline_book_on_translator_bump(
    version_file: &Path,
    binary_cache_dir: &Path,
    pipeline_book_path: &Path,
    current_translator_version: &str,
) -> std::io::Result<PipelineBookStatus> {
    let prev = std::fs::read_to_string(version_file).ok();
    let changed = prev.as_deref().map(str::trim) != Some(current_translator_version);
    let mut purged = 0usize;
    if changed {
        if binary_cache_dir.exists() {
            for entry in std::fs::read_dir(binary_cache_dir)? {
                let entry = entry?;
                let path = entry.path();
                if path != pipeline_book_path && path.is_file() {
                    // Count only caches actually removed; a locked or
                    // read-only file must not be reported as purged.
                    if std::fs::remove_file(&path).is_ok() {
                        purged += 1;
                    }
                }
            }
        }
        crate::present::write_atomic(version_file, current_translator_version.as_bytes())?;
    }
    Ok(PipelineBookStatus {
        translator_version_changed: changed,
        purged_binary_caches: purged,
        book_preserved: pipeline_book_path.exists(),
    })
}

/// Minimum driver PSO compile time (ms) before its binary blob is selectively
/// persisted to disk (`1.4`).
pub const SLOW_COMPILE_BLOB_THRESHOLD_MS: u64 = 250;

/// Returns the configured translator-independent PSO manifest path (`STRATA_PSO_MANIFEST`
/// or `XCL_PSO_MANIFEST`), if enabled.
pub fn pso_manifest_path() -> Option<PathBuf> {
    crate::envx::var("STRATA_PSO_MANIFEST")
        .or_else(|_| crate::envx::var("XCL_PSO_MANIFEST"))
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && v != "0")
        .map(PathBuf::from)
}

/// One translator-independent raw console shader + PSO descriptor record (`1.4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsoManifestEntry {
    pub pso_hash: u64,
    pub raw_shader_blobs: Vec<Vec<u8>>,
    pub pso_descriptor: Vec<u8>,
}

/// Streaming translator-independent pipeline manifest so `warm-up` can rebuild
/// every PSO cleanly after a translator change (`STRATA_PSO_MANIFEST`).
#[derive(Debug, Default)]
pub struct PsoManifest {
    entries: HashMap<u64, PsoManifestEntry>,
    order: Vec<u64>,
}

impl PsoManifest {
    pub fn record(&mut self, entry: PsoManifestEntry) -> bool {
        if self.entries.contains_key(&entry.pso_hash) {
            return false;
        }
        let hash = entry.pso_hash;
        self.entries.insert(hash, entry);
        self.order.push(hash);
        true
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &PsoManifestEntry> {
        self.order.iter().filter_map(|h| self.entries.get(h))
    }

    /// Encodes all recorded entries into a compact binary stream.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"SPMF");
        out.extend_from_slice(&(self.order.len() as u32).to_le_bytes());
        for entry in self.iter() {
            out.extend_from_slice(&entry.pso_hash.to_le_bytes());
            out.extend_from_slice(&(entry.raw_shader_blobs.len() as u32).to_le_bytes());
            for blob in &entry.raw_shader_blobs {
                out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                out.extend_from_slice(blob);
            }
            out.extend_from_slice(&(entry.pso_descriptor.len() as u32).to_le_bytes());
            out.extend_from_slice(&entry.pso_descriptor);
        }
        out
    }

    /// Decodes a manifest stream previously written by [`Self::encode`].
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 8 || &bytes[..4] != b"SPMF" {
            return None;
        }
        let mut cur = 4usize;
        let read_u32 = |c: &mut usize| -> Option<u32> {
            let v = u32::from_le_bytes(bytes.get(*c..c.checked_add(4)?)?.try_into().ok()?);
            *c += 4;
            Some(v)
        };
        let read_u64 = |c: &mut usize| -> Option<u64> {
            let v = u64::from_le_bytes(bytes.get(*c..c.checked_add(8)?)?.try_into().ok()?);
            *c += 8;
            Some(v)
        };
        let count = read_u32(&mut cur)? as usize;
        let mut manifest = Self::default();
        for _ in 0..count {
            let pso_hash = read_u64(&mut cur)?;
            let blob_count = read_u32(&mut cur)? as usize;
            // Each blob needs >= 4 bytes; never trust the count for allocation.
            let mut raw_shader_blobs =
                Vec::with_capacity(blob_count.min(bytes.len().saturating_sub(cur) / 4));
            for _ in 0..blob_count {
                let len = read_u32(&mut cur)? as usize;
                let end = cur.checked_add(len)?;
                let slice = bytes.get(cur..end)?;
                cur = end;
                raw_shader_blobs.push(slice.to_vec());
            }
            let desc_len = read_u32(&mut cur)? as usize;
            let end = cur.checked_add(desc_len)?;
            let pso_descriptor = bytes.get(cur..end)?.to_vec();
            cur = end;
            manifest.record(PsoManifestEntry {
                pso_hash,
                raw_shader_blobs,
                pso_descriptor,
            });
        }
        Some(manifest)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        crate::present::write_atomic(path, &self.encode())
    }

    pub fn load(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        Self::decode(&bytes)
    }
}

/// Selectively caches driver PSO blobs on disk when driver compilation took
/// `>= SLOW_COMPILE_BLOB_THRESHOLD_MS` (250 ms) (`1.4`).
#[derive(Debug)]
pub struct SlowCompileBlobCache {
    cache_dir: PathBuf,
    threshold_ms: u64,
    writer: AsyncPipelineCacheWriter,
}

impl SlowCompileBlobCache {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self::with_threshold(cache_dir, SLOW_COMPILE_BLOB_THRESHOLD_MS)
    }

    pub fn with_threshold(cache_dir: PathBuf, threshold_ms: u64) -> Self {
        Self {
            cache_dir,
            threshold_ms,
            writer: AsyncPipelineCacheWriter::default(),
        }
    }

    pub fn blob_path(&self, pso_hash: u64) -> PathBuf {
        self.cache_dir.join(format!("pso_{pso_hash:016x}.blob"))
    }

    /// Queues `driver_blob` for disk persistence only if `compile_ms >= threshold_ms`.
    /// Returns `true` when queued.
    pub fn maybe_cache(&mut self, pso_hash: u64, compile_ms: u64, driver_blob: Vec<u8>) -> bool {
        if compile_ms < self.threshold_ms || driver_blob.is_empty() {
            return false;
        }
        self.writer.enqueue(self.blob_path(pso_hash), driver_blob);
        true
    }

    pub fn flush(&mut self) -> std::io::Result<usize> {
        if !self.cache_dir.exists() {
            std::fs::create_dir_all(&self.cache_dir)?;
        }
        self.writer.flush_all()
    }

    pub fn load_blob(&self, pso_hash: u64) -> Option<Vec<u8>> {
        std::fs::read(self.blob_path(pso_hash)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_decode_rejects_hostile_counts_and_truncation() {
        let mut huge = b"SPMF".to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        huge.extend_from_slice(&1u64.to_le_bytes());
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(PsoManifest::decode(&huge).is_none());
        let mut good = PsoManifest::default();
        good.record(PsoManifestEntry {
            pso_hash: 7,
            raw_shader_blobs: vec![vec![1, 2, 3]],
            pso_descriptor: vec![9; 5],
        });
        let enc = good.encode();
        for cut in 0..enc.len() {
            assert!(PsoManifest::decode(&enc[..cut]).is_none(), "cut {cut}");
        }
        let mut seed = 0x1234_5678_u64;
        for _ in 0..500 {
            let mut b = enc.clone();
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let i = (seed >> 33) as usize % b.len();
            b[i] ^= (seed >> 8) as u8 | 1;
            let _ = PsoManifest::decode(&b);
        }
    }

    #[test]
    fn forecaster_blacklist_and_giant_deferrer() {
        let mut fc = PipelineForecaster::new(4);
        fc.observe(0xAA);
        fc.observe(0xBB);
        fc.observe(0xCC);
        assert_eq!(fc.predict_next(0xAA), &[0xBB]);
        assert_eq!(fc.predict_next(0xBB), &[0xCC]);

        let mut bl = PipelineBlacklist::default();
        bl.blacklist(0xDEAD);
        assert!(bl.is_blacklisted(0xDEAD));
        assert!(!bl.is_blacklisted(0xBEEF));

        let mut def = GiantShaderDeferrer::new(32 * 1024, 8);
        assert!(!def.submit(0x1111, 64 * 1024, false));
        assert!(def.submit(0x2222, 4 * 1024, false));
        assert_eq!(def.deferred_count(), 1);
        assert_eq!(def.drain_deferred_for_loading_screen(), vec![0x1111]);
    }

    #[test]
    fn pipeline_book_preserved_while_binary_cache_purged_on_version_bump() {
        let dir = std::env::temp_dir().join("strata_pipeline_book_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ver = dir.join("translator.ver");
        let book = dir.join("pipeline_book.txt");
        let bin = dir.join("pso_cache.bin");
        std::fs::write(&ver, "v1").unwrap();
        std::fs::write(&book, "0x1234\n").unwrap();
        std::fs::write(&bin, [1u8, 2, 3]).unwrap();

        let status = preserve_pipeline_book_on_translator_bump(&ver, &dir, &book, "v2").unwrap();
        assert!(status.translator_version_changed);
        assert!(status.book_preserved);
        assert!(status.purged_binary_caches >= 1);
        assert!(book.exists());
        assert!(!bin.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pso_manifest_round_trip_and_slow_compile_blob_cache() {
        let mut manifest = PsoManifest::default();
        assert!(manifest.record(PsoManifestEntry {
            pso_hash: 0xABCD_1234,
            raw_shader_blobs: vec![vec![1, 2, 3, 4], vec![5, 6]],
            pso_descriptor: vec![0xAA, 0xBB],
        }));
        assert!(!manifest.record(PsoManifestEntry {
            pso_hash: 0xABCD_1234,
            raw_shader_blobs: vec![],
            pso_descriptor: vec![],
        }));
        let decoded = PsoManifest::decode(&manifest.encode()).unwrap();
        assert_eq!(decoded.len(), 1);
        let entry = decoded.iter().next().unwrap();
        assert_eq!(entry.pso_hash, 0xABCD_1234);
        assert_eq!(entry.raw_shader_blobs.len(), 2);

        let dir = std::env::temp_dir().join(format!(
            "strata_slow_blob_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cache = SlowCompileBlobCache::new(dir.clone());
        assert!(!cache.maybe_cache(0x11, 249, vec![9, 9]));
        assert!(cache.maybe_cache(0x22, 250, vec![7, 8, 9]));
        assert_eq!(cache.flush().unwrap(), 1);
        assert_eq!(cache.load_blob(0x11), None);
        assert_eq!(cache.load_blob(0x22), Some(vec![7, 8, 9]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
