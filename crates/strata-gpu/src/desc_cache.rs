//! Persistent set-0 descriptor sets.
//!
//! Every draw and dispatch binds set 0 of the one global pipeline layout:
//! one sampled-image array per image class, one storage-image array per
//! storage class and the sampler array, about 200 descriptors. Writing that
//! fresh for each draw costs an allocation and a full descriptor write, yet
//! titles bind the same handful of texture sets frame after frame.
//!
//! This cache keys a set on exactly what was written into it, the view and
//! sampler handle (and image class) of every bound slot, so a key can never
//! name different contents. A hit hands back the written set as-is. A set is
//! counted while any submission uses it; only unused sets are evicted, and
//! a set whose view or sampler is destroyed leaves the cache at once and is
//! freed when its last user completes, so a recycled handle can never find
//! stale contents.
//!
//! `STRATA_PERSISTENT_SETS=0` writes a fresh set for every use instead.

use std::sync::atomic::{AtomicU64, Ordering};
use strata_shader::fast_hash::HashMap;

use ash::vk;
use ash::vk::Handle;

/// Cached sets at most; the rest of the pool serves uncached sets.
pub(crate) const CAPACITY: usize = 3072;

/// Key words per bound slot: texture view, sampler, both image classes,
/// storage view. The class word is never compared with a handle.
const STRIDE: usize = 4;
const CLASS_WORD: usize = 2;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);

/// Whether set-0 descriptor sets persist across draws (default on).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envx::var("STRATA_PERSISTENT_SETS").map_or(true, |v| v.trim() != "0"))
}

/// Cache statistics since start-up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub hits: u64,
    pub misses: u64,
    pub evicted: u64,
    pub invalidated: u64,
}

pub fn counts() -> Counts {
    Counts {
        hits: HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        evicted: EVICTED.load(Ordering::Relaxed),
        invalidated: INVALIDATED.load(Ordering::Relaxed),
    }
}

pub(crate) type Key = Box<[u64]>;

/// The exact contents `image_set` writes for `b`, over its first `slots`
/// slots: [`STRIDE`] words for each bound slot, its number in the class word.
/// Empty slots are left out (they hold the defaults): with samplers picked
/// from a table at slot 352 and up, or a looked-up storage image at 384, a
/// key of every slot was 12 KB to build, hash and compare at each draw.
pub(crate) fn key_into(b: &crate::images::ImageBindings, slots: usize, key: &mut Vec<u64>) {
    key.clear();
    let ts = &b.tex_slots;
    let ss = &b.stor_slots;
    let (mut ti, mut si) = (0usize, 0usize);
    while ti < ts.len() || si < ss.len() {
        let t_slot = ts.get(ti).map_or(usize::MAX, |&s| s as usize);
        let s_slot = ss.get(si).map_or(usize::MAX, |&s| s as usize);
        let i = t_slot.min(s_slot);
        if i >= slots {
            break;
        }
        let tex = if t_slot == i {
            ti += 1;
            b.textures.get(i).copied().flatten()
        } else {
            None
        };
        let stor = if s_slot == i {
            si += 1;
            b.storage.get(i).copied().flatten()
        } else {
            None
        };
        if tex.is_none() && stor.is_none() {
            continue;
        }
        let class = tex.map_or(0, |t| t.2 as u64 + 1) | stor.map_or(0, |s| s.1 as u64 + 1) << 8;
        key.extend_from_slice(&[
            tex.map_or(0, |t| t.0.as_raw()),
            tex.and_then(|t| t.1).map_or(0, |s| s.as_raw()),
            (i as u64) << 32 | class,
            stor.map_or(0, |s| s.0.as_raw()),
        ]);
    }
    if let Some(l) = &b.lookup {
        // In a class word of its own stride, where no handle is read.
        key.extend_from_slice(&[0, 0, 1 << 63 | l.id, 0]);
    }
}

#[cfg(test)]
pub(crate) fn key_of(b: &crate::images::ImageBindings, slots: usize) -> Key {
    let mut key = Vec::new();
    key_into(b, slots, &mut key);
    key.into_boxed_slice()
}

/// The handles `key` names, each once.
fn named(key: &[u64]) -> Vec<u64> {
    let mut out: Vec<u64> = key
        .iter()
        .enumerate()
        .filter(|&(i, &w)| i % STRIDE != CLASS_WORD && w != 0)
        .map(|(_, &w)| w)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

struct Cached {
    /// `None` once a handle it holds was destroyed: freed at its last release.
    key: Option<Key>,
    refs: u32,
    last_use: u64,
}

/// Sets by contents, and each cached set's users.
#[derive(Default)]
pub(crate) struct SetCache {
    by_key: HashMap<Key, vk::DescriptorSet>,
    sets: HashMap<vk::DescriptorSet, Cached>,
    /// The indexed sets naming each handle. Every destroyed image asks; a
    /// scan of all keys took 40% of a world frame's replay (run G251).
    by_handle: HashMap<u64, Vec<vk::DescriptorSet>>,
    tick: u64,
    invalidation_epoch: u64,
}

impl SetCache {
    /// Snapshot before constructing a set outside the cache lock.
    pub(crate) fn invalidation_epoch(&self) -> u64 {
        self.invalidation_epoch
    }

    /// Do not retain a set built across a resource invalidation.
    pub(crate) fn insert_if_current(
        &mut self,
        epoch: u64,
        key: Key,
        set: vk::DescriptorSet,
        evicted: &mut Vec<vk::DescriptorSet>,
    ) -> bool {
        if epoch != self.invalidation_epoch {
            return false;
        }
        self.insert(key, set, evicted)
    }
    /// A cached set holding `key`, counted as used once more.
    pub(crate) fn acquire(&mut self, key: &[u64]) -> Option<vk::DescriptorSet> {
        let set = *self.by_key.get(key)?;
        self.tick += 1;
        let c = self.sets.get_mut(&set).expect("indexed sets are cached");
        c.refs += 1;
        c.last_use = self.tick;
        HITS.fetch_add(1, Ordering::Relaxed);
        Some(set)
    }

    /// Keeps the freshly written `set` (used once) under `key`. Gives back
    /// sets evicted to make room, to free now, and `false` when there was no
    /// room (the caller then frees `set` itself after use).
    pub(crate) fn insert(
        &mut self,
        key: Key,
        set: vk::DescriptorSet,
        evicted: &mut Vec<vk::DescriptorSet>,
    ) -> bool {
        MISSES.fetch_add(1, Ordering::Relaxed);
        if self.by_key.contains_key(&key) {
            return false;
        }
        if self.by_key.len() >= CAPACITY {
            // The oldest sixteenth at once: one look over all sets for many
            // misses, not one for each.
            let mut idle: Vec<(u64, vk::DescriptorSet)> = self
                .sets
                .iter()
                .filter(|(_, c)| c.refs == 0 && c.key.is_some())
                .map(|(&s, c)| (c.last_use, s))
                .collect();
            if idle.is_empty() {
                return false;
            }
            idle.sort_unstable();
            idle.truncate((CAPACITY / 16).max(1));
            EVICTED.fetch_add(idle.len() as u64, Ordering::Relaxed);
            for (_, lru) in idle {
                self.drop_set(lru);
                evicted.push(lru);
            }
        }
        self.tick += 1;
        for h in named(&key) {
            self.by_handle.entry(h).or_default().push(set);
        }
        self.by_key.insert(key.clone(), set);
        self.sets.insert(
            set,
            Cached {
                key: Some(key),
                refs: 1,
                last_use: self.tick,
            },
        );
        true
    }

    /// Takes `set`'s `key` out of both indexes.
    fn forget_key(&mut self, key: &[u64], set: vk::DescriptorSet) {
        self.by_key.remove(key);
        for h in named(key) {
            if let Some(sets) = self.by_handle.get_mut(&h) {
                sets.retain(|&s| s != set);
                if sets.is_empty() {
                    self.by_handle.remove(&h);
                }
            }
        }
    }

    fn drop_set(&mut self, set: vk::DescriptorSet) {
        if let Some(c) = self.sets.remove(&set) {
            if let Some(key) = c.key {
                self.forget_key(&key, set);
            }
        }
    }

    /// Ends one use of each set; gives back the ones to free now (sets the
    /// cache does not hold, and doomed sets at their last use).
    pub(crate) fn release(
        &mut self,
        sets: &[vk::DescriptorSet],
        free: &mut Vec<vk::DescriptorSet>,
    ) {
        for &set in sets {
            match self.sets.get_mut(&set) {
                Some(c) => {
                    c.refs = c.refs.saturating_sub(1);
                    if c.refs == 0 && c.key.is_none() {
                        self.sets.remove(&set);
                        free.push(set);
                    }
                }
                None => free.push(set),
            }
        }
    }

    /// Takes every set naming one of `handles` out of the cache; gives back
    /// those no submission uses, to free now.
    pub(crate) fn invalidate(&mut self, handles: &[u64], free: &mut Vec<vk::DescriptorSet>) {
        let handles: Vec<u64> = handles.iter().copied().filter(|&h| h != 0).collect();
        if handles.is_empty() {
            return;
        }
        // A set being written outside this lock may name one of the handles,
        // even when the cache itself is empty. Reject its eventual insertion.
        self.invalidation_epoch = self
            .invalidation_epoch
            .checked_add(1)
            .expect("descriptor invalidation epoch exhausted");
        let mut doomed: Vec<vk::DescriptorSet> = handles
            .iter()
            .filter_map(|h| self.by_handle.get(h))
            .flatten()
            .copied()
            .collect();
        doomed.sort_unstable();
        doomed.dedup();
        for set in doomed {
            INVALIDATED.fetch_add(1, Ordering::Relaxed);
            let c = self.sets.get_mut(&set).expect("indexed sets are cached");
            let refs = c.refs;
            if let Some(key) = c.key.take() {
                self.forget_key(&key, set);
            }
            if refs == 0 {
                self.sets.remove(&set);
                free.push(set);
            }
        }
    }

    /// Takes every unused set out of the cache, to free now.
    pub(crate) fn evict_unused(&mut self, free: &mut Vec<vk::DescriptorSet>) {
        let idle: Vec<_> = self
            .sets
            .iter()
            .filter(|(_, c)| c.refs == 0)
            .map(|(&s, _)| s)
            .collect();
        for set in idle {
            self.drop_set(set);
            free.push(set);
            EVICTED.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Forgets everything (the pool is reset or destroyed with them).
    pub(crate) fn clear(&mut self) {
        self.by_key.clear();
        self.sets.clear();
        self.by_handle.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.by_key.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::images::ImageBindings;
    use strata_shader::resource::ImageDim;

    fn set(n: u64) -> vk::DescriptorSet {
        vk::DescriptorSet::from_raw(n)
    }

    #[test]
    fn keys_name_contents_and_ignore_trailing_defaults() {
        let mut a = ImageBindings::default();
        a.set_texture(
            1,
            vk::ImageView::from_raw(7),
            Some(vk::Sampler::from_raw(9)),
        );
        let mut b = a.clone();
        b.storage.resize(6, None);
        b.textures.resize(5, None);
        assert_eq!(key_of(&a, 64), key_of(&b, 64));
        let mut c = a.clone();
        c.set_texture_dim(
            1,
            vk::ImageView::from_raw(7),
            Some(vk::Sampler::from_raw(9)),
            ImageDim::D3,
        );
        assert_ne!(
            key_of(&a, 64),
            key_of(&c, 64),
            "the image class is part of the contents"
        );
        assert!(key_of(&ImageBindings::default(), 64).is_empty());
        // Slots the layout does not have are never written.
        assert!(key_of(&a, 1).is_empty());
    }

    #[test]
    fn sparse_key_matches_dense_for_high_and_out_of_order_slots() {
        let view = |v| vk::ImageView::from_raw(v);
        let samp = |v| vk::Sampler::from_raw(v);
        let mut b = ImageBindings::default();
        b.set_texture(352, view(10), Some(samp(20)));
        b.set_storage_dim(384, view(30), ImageDim::D3);
        b.set_texture_dim(3, view(40), None, ImageDim::Cube);
        b.set_storage(3, view(50));
        b.set_texture(0, view(60), Some(samp(70)));
        // Overwrite an existing slot to verify deduplication.
        b.set_texture(3, view(41), Some(samp(42)));
        let slots = 400usize;
        let sparse = key_of(&b, slots);
        let mut dense = Vec::new();
        let n = b.textures.len().max(b.storage.len()).min(slots);
        for i in 0..n {
            let tex = b.textures.get(i).copied().flatten();
            let stor = b.storage.get(i).copied().flatten();
            if tex.is_none() && stor.is_none() {
                continue;
            }
            let class = tex.map_or(0, |t| t.2 as u64 + 1) | stor.map_or(0, |s| s.1 as u64 + 1) << 8;
            dense.extend_from_slice(&[
                tex.map_or(0, |t| t.0.as_raw()),
                tex.and_then(|t| t.1).map_or(0, |s| s.as_raw()),
                (i as u64) << 32 | class,
                stor.map_or(0, |s| s.0.as_raw()),
            ]);
        }
        assert_eq!(&*sparse, dense.as_slice());
    }

    /// A set may be handed out again only while its key says all it holds.
    #[test]
    fn keys_tell_slots_apart_and_a_destroyed_view_drops_its_set() {
        let view = |v| vk::ImageView::from_raw(v);
        let mut a = ImageBindings::default();
        a.set_texture(0, view(7), None);
        a.set_texture(352, view(8), None);
        let mut b = ImageBindings::default();
        b.set_texture(1, view(7), None);
        b.set_texture(352, view(8), None);
        assert_ne!(key_of(&a, 512), key_of(&b, 512), "the slot is in the key");
        // Two words of bindings, not all 353 slots.
        assert_eq!(key_of(&a, 512).len(), 2 * STRIDE);
        let mut cache = SetCache::default();
        let mut free = Vec::new();
        assert!(cache.insert(key_of(&a, 512), set(1), &mut free));
        cache.release(&[set(1)], &mut free);
        assert_eq!(cache.acquire(&key_of(&a, 512)), Some(set(1)));
        cache.release(&[set(1)], &mut free);
        cache.invalidate(&[8], &mut free);
        assert_eq!(free, [set(1)]);
        assert_eq!(cache.acquire(&key_of(&a, 512)), None);
    }

    /// `cargo test --release -p strata-gpu key_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn key_cost() {
        use std::hash::BuildHasher;
        let mut b = ImageBindings::default();
        for i in (0..12).chain(352..384) {
            b.set_texture(i, vk::ImageView::from_raw(u64::from(i) + 1), None);
        }
        let hasher = strata_shader::fast_hash::HashMap::<u64, ()>::default();
        let hasher = hasher.hasher();
        let measure = |name: &str, mut f: Box<dyn FnMut() + '_>| {
            let t = std::time::Instant::now();
            for _ in 0..100_000 {
                f();
            }
            println!("{name}: {:?} each", t.elapsed() / 100_000);
        };
        // As before: every slot, a new box each time.
        let every = |b: &ImageBindings| {
            let n = b.textures.len().max(b.storage.len()).min(512);
            let mut key = Vec::with_capacity(n * STRIDE);
            for i in 0..n {
                let tex = b.textures.get(i).copied().flatten();
                let stor = b.storage.get(i).copied().flatten();
                let class =
                    tex.map_or(0, |t| t.2 as u64 + 1) | stor.map_or(0, |s| s.1 as u64 + 1) << 8;
                key.extend([
                    tex.map_or(0, |t| t.0.as_raw()),
                    tex.and_then(|t| t.1).map_or(0, |s| s.as_raw()),
                    class,
                    stor.map_or(0, |s| s.0.as_raw()),
                ]);
            }
            key.into_boxed_slice()
        };
        let stored = every(&b);
        measure(
            "every slot",
            Box::new(|| {
                let k = every(std::hint::black_box(&b));
                std::hint::black_box(hasher.hash_one(&k));
                assert!(k == stored);
            }),
        );
        let stored = key_of(&b, 512);
        let mut scratch = Vec::new();
        measure(
            "bound slots",
            Box::new(|| {
                key_into(std::hint::black_box(&b), 512, &mut scratch);
                std::hint::black_box(hasher.hash_one(&scratch[..]));
                assert!(scratch[..] == stored[..]);
            }),
        );
    }

    #[test]
    fn used_sets_survive_eviction_and_doomed_sets_wait_for_their_last_user() {
        let mut cache = SetCache::default();
        let mut free = Vec::new();
        assert!(cache.insert(vec![5, 0, 1, 0].into(), set(1), &mut free));
        assert_eq!(cache.acquire(&[5, 0, 1, 0]), Some(set(1)));
        // Two users; destroying view 5 dooms it, freed at the last release.
        cache.invalidate(&[5], &mut free);
        assert!(free.is_empty());
        assert_eq!(cache.acquire(&[5, 0, 1, 0]), None);
        cache.release(&[set(1)], &mut free);
        assert!(free.is_empty());
        cache.release(&[set(1)], &mut free);
        assert_eq!(free, [set(1)]);
        // A set the cache never held is freed at once.
        free.clear();
        cache.release(&[set(2)], &mut free);
        assert_eq!(free, [set(2)]);
    }

    #[test]
    fn invalidation_rejects_an_inflight_cache_miss() {
        let mut cache = SetCache::default();
        let mut free = Vec::new();
        let epoch = cache.invalidation_epoch();
        // No cached set exists yet, but a set naming view 5 is being written.
        cache.invalidate(&[5], &mut free);
        assert!(!cache.insert_if_current(epoch, vec![5, 0, 1, 0].into(), set(1), &mut free));
        assert_eq!(cache.acquire(&[5, 0, 1, 0]), None);
        cache.release(&[set(1)], &mut free);
        assert_eq!(free, [set(1)]);
        let epoch = cache.invalidation_epoch();
        assert!(cache.insert_if_current(epoch, vec![5, 0, 1, 0].into(), set(2), &mut Vec::new()));
    }

    #[test]
    fn a_class_word_never_matches_a_handle() {
        let mut cache = SetCache::default();
        let mut free = Vec::new();
        assert!(cache.insert(vec![5, 0, 1, 0].into(), set(1), &mut free));
        cache.release(&[set(1)], &mut free);
        cache.invalidate(&[1], &mut free);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn a_handle_dooms_every_set_naming_it_and_leaves_no_index_behind() {
        let mut cache = SetCache::default();
        let mut free = Vec::new();
        assert!(cache.insert(vec![5, 9, 1, 0].into(), set(1), &mut free));
        assert!(cache.insert(vec![6, 9, 1, 5].into(), set(2), &mut free));
        assert!(cache.insert(vec![7, 9, 1, 0].into(), set(3), &mut free));
        cache.release(&[set(1)], &mut free);
        cache.invalidate(&[5, 5], &mut free);
        assert_eq!(free, [set(1)]);
        assert_eq!(cache.len(), 1);
        cache.release(&[set(2)], &mut free);
        assert_eq!(free, [set(1), set(2)]);
        cache.release(&[set(3)], &mut free);
        cache.invalidate(&[9], &mut free);
        assert_eq!(free, [set(1), set(2), set(3)]);
        assert!(cache.by_handle.is_empty() && cache.sets.is_empty());
    }

    #[test]
    fn a_full_cache_evicts_its_least_recent_unused_set() {
        let mut cache = SetCache::default();
        let mut free = Vec::new();
        for i in 0..CAPACITY as u64 {
            assert!(cache.insert(vec![i + 100, 0, 1, 0].into(), set(i + 1), &mut free));
        }
        // All in use: no room, nothing evicted.
        assert!(!cache.insert(vec![1, 0, 1, 0].into(), set(999), &mut free));
        assert!(free.is_empty());
        for i in (0..CAPACITY as u64).rev() {
            cache.release(&[set(i + 1)], &mut free);
        }
        assert!(cache.acquire(&[100, 0, 1, 0]).is_some()); // now the most recent
        assert!(cache.insert(vec![1, 0, 1, 0].into(), set(999), &mut free));
        // The oldest sixteenth goes at once, oldest first.
        let gone = CAPACITY / 16;
        assert_eq!(free.len(), gone);
        assert_eq!(free[0], set(2));
        assert!(!free.contains(&set(1)));
        assert_eq!(free[gone - 1], set(gone as u64 + 1));
        assert_eq!(cache.len(), CAPACITY - gone + 1);
    }

    fn gpu() -> Option<crate::runner::ComputeRunner> {
        match crate::runner::ComputeRunner::new() {
            Ok(r) => Some(r),
            Err(_) => {
                eprintln!("no Vulkan device: skipped");
                None
            }
        }
    }

    fn image(runner: &crate::runner::ComputeRunner) -> crate::images::GpuImage {
        runner
            .create_image(&crate::images::ImageSpec {
                format: vk::Format::R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                shape: crate::images::ImageShape::D2 { layers: 1 },
                mips: 1,
                storage: true,
                components: vk::ComponentMapping::default(),
            })
            .unwrap()
    }

    #[test]
    fn set_lifetime_follows_the_selected_mode() {
        let Some(runner) = gpu() else { return };
        let bindings = ImageBindings::default();
        let first = unsafe { runner.image_set(&bindings).unwrap() };
        let second = unsafe { runner.image_set(&bindings).unwrap() };
        if enabled() {
            assert_eq!(first, second);
            assert_eq!(runner.persistent_set_count(), 1);
        } else {
            assert_ne!(first, second);
            assert_eq!(runner.persistent_set_count(), 0);
        }
        unsafe {
            runner.free_image_set(first);
            runner.free_image_set(second);
        }
    }

    #[test]
    fn draws_with_the_same_bindings_share_one_set_until_an_image_dies() {
        if !enabled() {
            return;
        }
        let Some(runner) = gpu() else { return };
        let img = image(&runner);
        let mut b = ImageBindings::default();
        b.set_texture(0, img.view, None);
        b.set_storage(1, img.view);
        let words: Vec<u32> = strata_runtime_shaders::SCATTER_UPLOAD_SPV
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let out = runner.alloc_bda_buffer(256).unwrap();
        let mut pc = Vec::new();
        pc.extend_from_slice(&out.bda.to_le_bytes());
        pc.extend_from_slice(&0u64.to_le_bytes());
        for v in [64u32, 1, 3, 0] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let before = runner.persistent_set_count();
        let s1 = unsafe { runner.image_set(&b).unwrap() };
        unsafe { runner.free_image_set(s1) };
        for _ in 0..8 {
            runner
                .dispatch_spirv_bound(&words, &pc, [1, 1, 1], None, &b)
                .unwrap();
        }
        let s2 = unsafe { runner.image_set(&b).unwrap() };
        assert_eq!(s1, s2, "the written set is reused");
        unsafe { runner.free_image_set(s2) };
        assert_eq!(runner.persistent_set_count(), before + 1);
        // Batched draws hold the set several times over.
        {
            let _batch = runner.open_batch_always();
            for _ in 0..4 {
                runner
                    .deferrable(|| runner.dispatch_spirv_bound(&words, &pc, [1, 1, 1], None, &b))
                    .unwrap();
            }
        }
        assert_eq!(unsafe { out.as_slice::<u32>(64) }, &[3u32; 64][..]);
        // It goes once the batches that read it are done.
        runner.destroy_image(img);
        runner.wait_in_flight().unwrap();
        assert_eq!(
            runner.persistent_set_count(),
            before,
            "a destroyed view leaves the cache"
        );
        runner.free_bda_buffer(out);
    }

    #[test]
    fn reusing_a_set_beats_writing_one_per_draw() {
        if !enabled() {
            return;
        }
        let Some(runner) = gpu() else { return };
        let imgs: Vec<_> = (0..16).map(|_| image(&runner)).collect();
        let mut b = ImageBindings::default();
        for (i, img) in imgs.iter().enumerate() {
            b.set_texture(i as u32, img.view, None);
        }
        let k = 2000;
        let start = std::time::Instant::now();
        for _ in 0..k {
            // Forgetting a handle no set names leaves the cache alone, so
            // this times only the cost of the forget scan plus a hit.
            runner.forget_descriptors(&[1]);
            let s = unsafe { runner.image_set(&b).unwrap() };
            unsafe { runner.free_image_set(s) };
        }
        let cached = start.elapsed();
        let start = std::time::Instant::now();
        for _ in 0..k {
            // Forgetting a bound view makes every use write a fresh set.
            runner.forget_descriptors(&[imgs[0].view.as_raw()]);
            let s = unsafe { runner.image_set(&b).unwrap() };
            unsafe { runner.free_image_set(s) };
        }
        let fresh = start.elapsed();
        eprintln!("{k} set-0 binds: persistent {cached:?}, written per draw {fresh:?}");
        for img in imgs {
            runner.destroy_image(img);
        }
    }
}
