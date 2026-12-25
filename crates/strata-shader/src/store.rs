//! Persistent versioned shader store for ahead-of-time batch translation.
//!
//! Wraps [`crate::cache::ShaderDiskCache`] with a line-delimited manifest
//! (`manifest_v<N>.tsv`) recording each shader's content hash, stage, source
//! tag, and SPIR-V word count so interrupted batch runs can resume without
//! re-translating already-stored entries.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cache::{
    COMPILER_VERSION, ShaderDiskCache, hash_rdna2, hash_rdna2_for_stage, hash_words,
};
use crate::container::ShaderStage;
use crate::coverage::{Program, translate_module};

fn program_key(program: &Program) -> u64 {
    let (stage_id, ssa_stage) = match program.stage {
        None | Some(ShaderStage::Compute) => (0u32, crate::ssa::Stage::Compute),
        Some(ShaderStage::Vertex) => (1, crate::ssa::Stage::Vertex),
        Some(ShaderStage::Pixel) => (2, crate::ssa::Stage::Pixel),
        Some(ShaderStage::Geometry) => (3, crate::ssa::Stage::Geometry),
        Some(ShaderStage::Hull) => (4, crate::ssa::Stage::TessControl),
        Some(ShaderStage::Domain) => (5, crate::ssa::Stage::TessEval),
        Some(ShaderStage::Mesh) => (6, crate::ssa::Stage::Mesh),
        Some(ShaderStage::Amplification) => (7, crate::ssa::Stage::Task),
        Some(ShaderStage::Library) => (8, crate::ssa::Stage::Compute),
        Some(ShaderStage::Unknown(code)) => (256 + u32::from(code), crate::ssa::Stage::Compute),
    };
    let [x, y, z] = program.workgroup_size.unwrap_or([64, 1, 1]);
    let base = hash_rdna2_for_stage(ssa_stage, &program.words);
    if [x, y, z] == [64, 1, 1] && stage_id < 8 {
        base
    } else {
        hash_words(base ^ 0x51cd_48ef_2cd0_0478, [stage_id, x, y, z])
    }
}

/// Returns true when fail-closed cache-only mode (`STRATA_CACHE_ONLY=1` or
/// `STRATA_SHADER_CACHE_ONLY=1`) is enabled.
pub fn cache_only_mode() -> bool {
    crate::envx::var_os("STRATA_CACHE_ONLY").is_some_and(|v| v != "0")
        || crate::cache::cache_only_mode_enabled()
}

/// One persisted shader entry in the versioned store manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreRecord {
    pub hash: u64,
    pub stage: String,
    pub source: String,
    pub spirv_words: usize,
}

/// Statistics from a batch pre-translation pass.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BatchStats {
    pub total: usize,
    pub skipped_cached: usize,
    pub newly_translated: usize,
    pub failed: usize,
}

/// Versioned on-disk shader store with incremental manifest tracking.
pub struct ShaderStore {
    cache: ShaderDiskCache,
    records: BTreeMap<u64, StoreRecord>,
}

impl ShaderStore {
    pub fn open(dir: impl Into<PathBuf>) -> Self {
        let cache = ShaderDiskCache::new(dir);
        let records = Self::load_manifest(cache.dir());
        Self { cache, records }
    }

    fn manifest_path(dir: &Path) -> PathBuf {
        dir.join(format!("manifest_v{COMPILER_VERSION}.tsv"))
    }

    fn load_manifest(dir: &Path) -> BTreeMap<u64, StoreRecord> {
        let mut map = BTreeMap::new();
        let Ok(text) = std::fs::read_to_string(Self::manifest_path(dir)) else {
            return map;
        };
        for line in text.lines() {
            let mut cols = line.split('\t');
            let (Some(h), Some(stage), Some(words), Some(source)) =
                (cols.next(), cols.next(), cols.next(), cols.next())
            else {
                continue;
            };
            if let (Ok(hash), Ok(spirv_words)) =
                (u64::from_str_radix(h, 16), words.parse::<usize>())
            {
                map.insert(
                    hash,
                    StoreRecord {
                        hash,
                        stage: stage.to_string(),
                        source: source.to_string(),
                        spirv_words,
                    },
                );
            }
        }
        map
    }

    fn save_manifest(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(self.cache.dir())?;
        let mut buf = String::new();
        for rec in self.records.values() {
            buf.push_str(&format!(
                "{:016x}\t{}\t{}\t{}\n",
                rec.hash,
                rec.stage,
                rec.spirv_words,
                rec.source.replace(['\t', '\n', '\r'], " ")
            ));
        }
        let path = Self::manifest_path(self.cache.dir());
        let tmp = path.with_extension("tsv.tmp");
        std::fs::write(&tmp, buf)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn contains_words(&self, rdna2_words: &[u32]) -> bool {
        let key = hash_rdna2(rdna2_words);
        self.records.contains_key(&key) && self.cache.load(rdna2_words).is_some()
    }

    pub fn load(&self, rdna2_words: &[u32]) -> Option<Vec<u32>> {
        self.cache.load(rdna2_words)
    }

    pub fn records(&self) -> impl Iterator<Item = &StoreRecord> {
        self.records.values()
    }

    /// Translate and persist every program not already in the store,
    /// parallelizing translation and atomic cache writes across available CPU cores.
    pub fn ingest_programs(&mut self, programs: &[Program]) -> std::io::Result<BatchStats> {
        let mut stats = BatchStats {
            total: programs.len(),
            ..Default::default()
        };

        let mut seen_pending: HashSet<u64> = HashSet::new();
        let mut pending: Vec<(u64, &Program)> = Vec::new();
        let mut duplicate_keys: Vec<u64> = Vec::new();

        for prog in programs {
            let key = program_key(prog);
            if self.records.contains_key(&key) && self.cache.load_key(key).is_some() {
                stats.skipped_cached += 1;
                continue;
            }
            if seen_pending.insert(key) {
                pending.push((key, prog));
            } else {
                duplicate_keys.push(key);
            }
        }

        if !pending.is_empty() {
            enum WorkOutcome {
                Translated(StoreRecord),
                Failed,
                IoError(std::io::Error),
            }

            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(pending.len());

            let translate_one =
                |key: u64, prog: &Program, cache: &ShaderDiskCache| -> WorkOutcome {
                    let (_, Some(spirv)) = translate_module(prog) else {
                        return WorkOutcome::Failed;
                    };
                    if let Err(err) = cache.store_key(key, &spirv) {
                        return WorkOutcome::IoError(err);
                    }
                    WorkOutcome::Translated(StoreRecord {
                        hash: key,
                        stage: format!("{:?}", prog.stage.unwrap_or(ShaderStage::Compute)),
                        source: prog.source.clone(),
                        spirv_words: spirv.len(),
                    })
                };

            let outcomes: Vec<WorkOutcome> = if workers <= 1 {
                pending
                    .iter()
                    .map(|&(key, prog)| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            translate_one(key, prog, &self.cache)
                        }))
                        .unwrap_or_else(|_| {
                            eprintln!(
                                "[strata-shader] worker panic while translating shader {key:#018x}"
                            );
                            WorkOutcome::Failed
                        })
                    })
                    .collect()
            } else {
                let next = AtomicUsize::new(0);
                let cache = &self.cache;
                let pending_slice = &pending;
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let idx = next.fetch_add(1, Ordering::Relaxed);
                                if idx >= pending_slice.len() {
                                    break;
                                }
                                let (key, prog) = pending_slice[idx];
                                let outcome = std::panic::catch_unwind(
                                    std::panic::AssertUnwindSafe(|| {
                                        translate_one(key, prog, cache)
                                    }),
                                )
                                .unwrap_or_else(|_| {
                                    eprintln!(
                                        "[strata-shader] worker panic while translating shader {key:#018x}"
                                    );
                                    WorkOutcome::Failed
                                });
                                local.push(outcome);
                            }
                            local
                        }));
                    }
                    let mut all = Vec::with_capacity(pending_slice.len());
                    for handle in handles {
                        match handle.join() {
                            Ok(local) => all.extend(local),
                            Err(_) => {
                                eprintln!(
                                    "[strata-shader] ingest_programs worker thread panicked unexpectedly"
                                );
                            }
                        }
                    }
                    all
                })
            };

            let missing_from_panics = pending.len().saturating_sub(outcomes.len());
            if missing_from_panics > 0 {
                stats.failed += missing_from_panics;
            }

            let mut first_io_err: Option<std::io::Error> = None;
            for outcome in outcomes {
                match outcome {
                    WorkOutcome::Translated(rec) => {
                        self.records.insert(rec.hash, rec);
                        stats.newly_translated += 1;
                    }
                    WorkOutcome::Failed => {
                        stats.failed += 1;
                    }
                    WorkOutcome::IoError(err) => {
                        if first_io_err.is_none() {
                            first_io_err = Some(err);
                        }
                    }
                }
            }
            if let Some(err) = first_io_err {
                return Err(err);
            }
        }

        for key in duplicate_keys {
            if self.records.contains_key(&key) {
                stats.skipped_cached += 1;
            } else {
                stats.failed += 1;
            }
        }

        self.save_manifest()?;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::encode;

    #[test]
    fn persists_and_resumes_batch_translation() {
        let dir = std::env::temp_dir().join("strata_shader_store_test");
        let _ = std::fs::remove_dir_all(&dir);
        let prog = Program {
            source: "synthetic.pack@0x10".to_string(),
            stage: Some(ShaderStage::Compute),
            workgroup_size: None,
            words: vec![encode::s_endpgm()],
            pixel: (None, 0),
        };

        let mut store = ShaderStore::open(&dir);
        let first = store.ingest_programs(std::slice::from_ref(&prog)).unwrap();
        assert_eq!(first.newly_translated, 1);
        assert_eq!(first.skipped_cached, 0);

        // Re-open and verify incremental resume skips already-stored entry.
        let mut reopened = ShaderStore::open(&dir);
        assert_eq!(reopened.len(), 1);
        let second = reopened.ingest_programs(&[prog]).unwrap();
        assert_eq!(second.newly_translated, 0);
        assert_eq!(second.skipped_cached, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_ingest_handles_batch_and_duplicates() {
        let dir = std::env::temp_dir().join(format!(
            "strata_shader_store_parallel_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let mut programs = Vec::new();
        for i in 0..8u32 {
            programs.push(Program {
                source: format!("batch.pack@{i:#x}"),
                stage: Some(ShaderStage::Compute),
                workgroup_size: Some([64, 1, i + 1]),
                words: vec![encode::s_endpgm()],
                pixel: (None, 0),
            });
        }
        // Duplicate of entry 0 within the same batch.
        programs.push(programs[0].clone());

        let mut store = ShaderStore::open(&dir);
        let stats = store.ingest_programs(&programs).unwrap();
        assert_eq!(stats.total, 9);
        assert_eq!(stats.newly_translated, 8);
        assert_eq!(stats.skipped_cached, 1);
        assert_eq!(stats.failed, 0);
        assert_eq!(store.len(), 8);

        // Re-running the entire batch skips all 9.
        let second = store.ingest_programs(&programs).unwrap();
        assert_eq!(second.newly_translated, 0);
        assert_eq!(second.skipped_cached, 9);
        assert_eq!(second.failed, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
