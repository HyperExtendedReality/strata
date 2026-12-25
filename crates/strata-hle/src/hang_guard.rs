//! Hang guard: shaders that hang the GPU are left out from the next start, and shaders known to
//! hang a card or to show nothing on it are left out from the first. GPL-3.0-or-later.
//!
//! Shaders are named as victory names them: the first 16 hex digits of the
//! BLAKE3 hash of the shader blob the title passes to pipeline creation, so
//! victory's lists apply as they are.
//!
//! When the device is lost, the shaders whose pipelines were first bound in
//! the 5 s before the last first bind are written to `hang_guard.txt`, under a
//! `translator <hash>` section matching `strata_shader::cache::COMPILER_SOURCE_HASH`:
//! `hang <unix seconds> <stage>:<hash> ...` (a hang right after something new
//! is drawn is most likely that new thing). At start the file is read: only
//! `hang ` lines under the current translator hash section apply (legacy
//! unversioned lines and records from previous translator hashes are ignored
//! so stale hangs never permanently ban shaders after compiler fixes). Within
//! the active section, a vertex, mesh or compute shader named once is left
//! out, a pixel shader (shared by many pipelines) only when two hangs name it. Deleting
//! the file brings them all back. victory also narrows a hang to the lists
//! the card stopped in from D3D12 breadcrumbs; Strata's Vulkan device has
//! none on this driver, so the time window alone decides.
//!
//! Switches: `STRATA_HANG_GUARD=0` turns it off; `STRATA_HANG_GUARD_FILE`
//! puts the file elsewhere (default `%LOCALAPPDATA%\strata\hang_guard.txt`);
//! `STRATA_SKIP_FILE=<path>` adds a list of hashes (victory's format: one
//! 16-digit hex hash a line, `#` comments); `STRATA_RX580_SKIP=0` keeps the
//! built-in lists off (on by default on GPUs without hardware ray tracing),
//! `STRATA_RX580_SKIP=all` adds victory's quality cuts (fog, AO, ...).
//! `STRATA_RT_RESOLVE=1` keeps the ray-hit shading programs on such GPUs.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long before the last first bind a first bind still counts as new.
const NEW_FOR: Duration = Duration::from_secs(5);
/// First binds kept.
const KEPT: usize = 4096;

/// Default ray-tracing skip groups: passes a card without ray tracing gains nothing from
/// (`bvhskin`, `sptrace`, `sprays`, `spfilter`, `spinject`). `skip_killfx.txt` is NOT included by
/// default because that speculative kill-effect list swept in core blit, Bink video, and post-FX
/// footage shaders (`PS_Blit_f0d2c907`, `PS_Bink_a55b8f10`,
/// `PS_PostFXFootage_{Normal,Screen}_TexSingleRGBA_24ae57cf`). It remains opt-in via
/// `STRATA_RX580_SKIP=killfx` or `STRATA_RX580_SKIP=all`.
const RX580_LISTS: [&str; 5] = [
    include_str!("../data/rx580_skip/skip_bvhskin.txt"),
    include_str!("../data/rx580_skip/skip_sptrace.txt"),
    include_str!("../data/rx580_skip/skip_sprays.txt"),
    include_str!("../data/rx580_skip/skip_spfilter.txt"),
    include_str!("../data/rx580_skip/skip_spinject.txt"),
];

/// Opt-in `skip_killfx.txt` (`STRATA_RX580_SKIP=killfx` or `all`).
const RX580_KILLFX_LIST: &str = include_str!("../data/rx580_skip/skip_killfx.txt");

/// Menu-switched quality cuts: passes left out for speed, not because they hang. They are opt-in
/// with `STRATA_RX580_SKIP=all`. Left out by default they took ~210 compute shaders (fog volumes,
/// AO, far shadows, cloud bake) out of every frame, so the scene's composite read their
/// never-written outputs.
const RX580_QUALITY_LISTS: [&str; 4] = [
    include_str!("../data/rx580_skip/skip_fog.txt"),
    include_str!("../data/rx580_skip/skip_cloudbake.txt"),
    include_str!("../data/rx580_skip/skip_farshadow.txt"),
    include_str!("../data/rx580_skip/skip_ao.txt"),
];

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !cfg!(test) && !crate::envx::var("STRATA_HANG_GUARD").is_ok_and(|v| v.trim() == "0")
    })
}

/// Returns `true` when ray tracing is off, or the RX 580 RT skip lists are active on a card
/// without it (and `STRATA_FORCE_BVH_BUILD != 1`), allowing `BuildAccel` / `CopyAccel` CPU BVH builds to be skipped.
pub fn rx580_rt_skipped() -> bool {
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| {
        let lists = on() && !crate::envx::var("STRATA_RX580_SKIP").is_ok_and(|v| v.trim() == "0");
        !cfg!(test)
            && !bvh_builds_forced()
            && (!strata_gpu::raytracing::enabled()
                || (lists && !strata_gpu::raytracing::card_traces()))
    })
}

/// `STRATA_FORCE_BVH_BUILD=1`: structures are built whatever the defaults say.
pub fn bvh_builds_forced() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED
        .get_or_init(|| crate::envx::var("STRATA_FORCE_BVH_BUILD").is_ok_and(|v| v.trim() == "1"))
}

fn file() -> Option<PathBuf> {
    if let Ok(path) = crate::envx::var("STRATA_HANG_GUARD_FILE")
        && !path.trim().is_empty()
    {
        return Some(PathBuf::from(path.trim()));
    }
    let local = std::env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(local).join("strata").join("hang_guard.txt"))
}

/// A shader's name: the first 8 bytes of BLAKE3 over its blob, as victory
/// writes them (16 hex digits).
pub fn title_hash(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// Whether compute program `blob` only shades what rays hit (`CS_RaytracingResolve_*`, ~1,000
/// programs, one a material) on a GPU that builds no ray-tracing structures. The passes that fill
/// its ray lists are left out there ([`RX580_LISTS`]), so it shades no hits and reads lists nothing
/// wrote; each also takes the driver 20 to 80 s to compile. Run G245 lost the RX 580 as
/// `ped_standard_lod_cutout:CS_RaytracingResolve_ae7b7f3c` came ready. `STRATA_RT_RESOLVE=1` runs
/// them.
pub fn ray_resolve_left_out(blob: &[u8], no_rt: bool) -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    no_rt
        && rx580_rt_skipped()
        && !*ASKED
            .get_or_init(|| crate::envx::var("STRATA_RT_RESOLVE").is_ok_and(|v| v.trim() == "1"))
        && shades_ray_hits(blob)
}

fn shades_ray_hits(blob: &[u8]) -> bool {
    crate::cull_first::program_name(blob).is_some_and(|n| {
        n.rsplit(':')
            .next()
            .is_some_and(|n| n.starts_with("CS_RaytracingResolve"))
    })
}

/// The 16-digit hex words of `text`.
fn hashes(text: &str) -> impl Iterator<Item = u64> + '_ {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() == 16 && w.bytes().all(|b| b.is_ascii_hexdigit()))
        .filter_map(|w| u64::from_str_radix(w, 16).ok())
}

/// The most shaders a hang may name and still leave them out. victory
/// leaves out only the new shaders of the lists the card's breadcrumbs say
/// it stopped in, and nothing when it cannot narrow them so; Strata's
/// Vulkan device has no breadcrumbs here, so the time window alone names
/// them, which is evidence only when it names few. A hang at the first
/// in-game frame named 72 (every shader that frame first bound), and the
/// scene's own vertex shaders were left out from every later start: the
/// game ran in play behind a black screen (runs 217/218).
const MAX_NAMED: usize = 2;
/// Upper bound on shaders in a "wide" hang line that may still be intersected
/// across two hangs. Giant first-frame bursts (hundreds of shaders bound in
/// 5 s when 3D rendering starts) otherwise intersect and ban hundreds of core
/// 3D compute shaders (runs 333-336 banned 396 compute shaders from 894/888-shader
/// lines, leaving the 3D scene plane completely black).
const MAX_WIDE: usize = 16;

/// Returns `(banned_hashes, ignored_stale_lines)` from `text`, honoring only
/// `hang ` lines that follow a `translator <hash>` header matching
/// `current_translator`. Legacy unversioned lines and entries from other
/// translator hashes are counted as ignored so stale hangs from earlier
/// compiler versions never permanently ban shaders.
fn banned_for(text: &str, current_translator: &str) -> (HashSet<u64>, usize) {
    let mut active = false;
    let mut ignored = 0usize;
    let mut active_lines = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(tag) = line.strip_prefix("translator ") {
            active = tag.trim() == current_translator;
            continue;
        }
        if line.starts_with("hang ") {
            if active {
                active_lines.push(line);
            } else {
                ignored += 1;
            }
        }
    }
    let mut wide: HashMap<u64, u32> = HashMap::new();
    for line in active_lines.iter().copied().filter(|l| {
        let n = l.split_whitespace().count().saturating_sub(2);
        n > MAX_NAMED && n <= MAX_WIDE
    }) {
        let mut seen = HashSet::new();
        for word in line.split_whitespace().skip(2) {
            if let Some((stage, hash)) = word.split_once(':')
                && stage == "compute"
                && let Ok(hash) = u64::from_str_radix(hash, 16)
                && seen.insert(hash)
            {
                *wide.entry(hash).or_default() += 1;
            }
        }
    }
    let mut counts: HashMap<(bool, u64), u32> = HashMap::new();
    for line in active_lines
        .iter()
        .copied()
        .filter(|l| l.split_whitespace().count().saturating_sub(2) <= MAX_NAMED)
    {
        let mut seen = HashSet::new();
        for word in line.split_whitespace().skip(2) {
            let Some((stage, hash)) = word.split_once(':') else {
                continue;
            };
            let Ok(hash) = u64::from_str_radix(hash, 16) else {
                continue;
            };
            if seen.insert(hash) {
                *counts.entry((stage == "pixel", hash)).or_default() += 1;
            }
        }
    }
    let set = counts
        .into_iter()
        .filter(|&((pixel, _), n)| n >= if pixel { 2 } else { 1 })
        .map(|((_, h), _)| h)
        .chain(wide.into_iter().filter(|&(_, n)| n >= 2).map(|(h, _)| h))
        .collect();
    (set, ignored)
}

/// Whether appending a `hang ` line to `existing` needs a leading newline and/or
/// a `translator <current>` header line first.
fn append_prefix_for(existing: &str, current_translator: &str) -> (bool, bool) {
    let needs_newline = !existing.is_empty() && !existing.ends_with('\n');
    let last_tag = existing
        .lines()
        .filter_map(|l| l.trim().strip_prefix("translator "))
        .map(str::trim)
        .next_back();
    let needs_header = last_tag != Some(current_translator);
    (needs_newline, needs_header)
}

/// Every hash left out: built-in lists (when `no_rt`), the skip file and the
/// hang file. Read once, at the first pipeline.
fn skip_set(no_rt: bool, vendor_id: u32) -> &'static HashSet<u64> {
    static SET: OnceLock<HashSet<u64>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut set = HashSet::new();
        let switch = crate::envx::var("STRATA_RX580_SKIP").map(|v| v.trim().to_ascii_lowercase());
        let builtin = no_rt && (switch.as_deref() != Ok("0"));
        if builtin {
            for list in RX580_LISTS {
                set.extend(hashes(list));
            }
            if matches!(switch.as_deref(), Ok("all" | "killfx")) {
                set.extend(hashes(RX580_KILLFX_LIST));
            }
            if matches!(switch.as_deref(), Ok("all")) {
                for list in RX580_QUALITY_LISTS {
                    set.extend(hashes(list));
                }
            }
            // A card with ray tracing, turned off, is not one of these.
            if !strata_gpu::raytracing::card_traces() {
                // (here the clamp bounds them, the expansion has no loop, and its
                // 143 other builds draw buildings and signs. It draws too.)
                // run329: 11.3s GPU hang / device lost on RX 580.
                set.insert(0x6240_622d_2584_21b8);
            }
            // RT compute shader hung RX 580 in G181 (hang 1797772076).
            set.insert(0x2706_619c_cc47_630b);
        }
        // Confirmed solo compute hang on NVIDIA RTX 5060 (Vulkan 1.4). Note: the 5 AMD
        // `DEFAULT_NO_LIVE_QUADS` pixel shaders (35dff737, 43fc2af1, 59b1ba49, b3756505, c10e7d95)
        // are no longer skipped after switching pixel discard to direct
        // `OpDemoteToHelperInvocation` (verified hang-free for 8 min in G226).
        if vendor_id == 0x10de {
            set.insert(0x052a_2316_a03b_9ba1);
        }
        let mut from_file = 0;
        if let Ok(path) = crate::envx::var("STRATA_SKIP_FILE")
            && let Ok(text) = std::fs::read_to_string(path.trim())
        {
            let before = set.len();
            set.extend(hashes(&text));
            from_file = set.len() - before;
        }
        let translator = strata_shader::cache::COMPILER_SOURCE_HASH;
        let mut from_hangs = 0;
        let mut ignored_stale = 0;
        if let Some(text) = file().and_then(|p| std::fs::read_to_string(p).ok()) {
            let before = set.len();
            let (active_banned, ignored) = banned_for(&text, translator);
            set.extend(active_banned);
            from_hangs = set.len() - before;
            ignored_stale = ignored;
        }
        // `STRATA_HANG_GUARD_ALLOW=<hash,...>`: shaders that run whatever
        // the lists and earlier hangs say (to test whether one still hangs).
        let mut allowed = 0;
        if let Ok(text) = crate::envx::var("STRATA_HANG_GUARD_ALLOW") {
            for h in hashes(&text.replace(',', " ")) {
                allowed += usize::from(set.remove(&h));
            }
        }
        if allowed > 0 {
            crate::crash::log_line(&format!(
                "hang guard: {allowed} shaders allowed by STRATA_HANG_GUARD_ALLOW"
            ));
        }
        crate::crash::log_line(&format!(
            "hang guard: {} shaders left out ({} built-in for GPUs without ray tracing, {from_file} from STRATA_SKIP_FILE, {from_hangs} from earlier GPU hangs, {ignored_stale} stale hang record(s) ignored for translator {translator})",
            set.len(),
            if builtin { "with the lists" } else { "without the lists" },
        ));
        set
    })
}

#[derive(Default)]
struct State {
    /// The named stages of each pipeline, by pipeline key.
    stages: HashMap<u64, Vec<(&'static str, u64)>>,
    /// The compute shader's title hash, by its translated SPIR-V's hash
    /// ([`note_spirv`]): diagnostics name passes as the siblings do, and
    /// the name survives a new compiler version.
    titles: HashMap<u64, u64>,
    /// Pipelines left out.
    skipped: HashSet<u64>,
    /// Pipelines bound at least once.
    bound: HashSet<u64>,
    /// First binds, newest last.
    recent: VecDeque<(Instant, &'static str, u64)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

/// `STRATA_SHADER_DUMP=<hash>[,<hash>...]`: the title blobs of those
/// shaders are written once to `%LOCALAPPDATA%\strata\shader-<hash>.bin`.
fn dump_wanted(stages: &[(&'static str, &[u8])]) {
    static WANTED: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let wanted = WANTED.get_or_init(|| {
        crate::envx::var("STRATA_SHADER_DUMP")
            .map(|v| {
                v.split(',')
                    .filter_map(|h| u64::from_str_radix(h.trim(), 16).ok())
                    .collect()
            })
            .unwrap_or_default()
    });
    // `STRATA_SHADER_DUMP_NAMES=<part>[,<part>...]`: also dump programs whose
    // container name (`..._Wrapped`) contains one of the parts.
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| {
        crate::envx::var("STRATA_SHADER_DUMP_NAMES")
            .map(|v| {
                v.split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    if wanted.is_empty() && names.is_empty() {
        return;
    }
    for &(stage, blob) in stages {
        if blob.is_empty() {
            continue;
        }
        let hash = title_hash(blob);
        let named = !names.is_empty()
            && crate::cull_first::program_name(blob)
                .is_some_and(|n| names.iter().any(|p| n.contains(p.as_str())));
        if !wanted.contains(&hash) && !named {
            continue;
        }
        let Some(dir) = std::env::var_os("LOCALAPPDATA") else {
            return;
        };
        let path = std::path::Path::new(&dir)
            .join("strata")
            .join(format!("shader-{hash:016x}.bin"));
        if !path.exists() && std::fs::write(&path, blob).is_ok() {
            crate::crash::log_line(&format!(
                "shader dump: {stage} shader {hash:016x} -> {}",
                path.display()
            ));
        }
    }
}

/// A pipeline `key` was made from `stages` (stage name, title blob; empty
/// blobs are absent stages). `no_rt`: the GPU has no hardware ray tracing.
/// `vendor_id`: PCI vendor ID (e.g. `0x10de` NVIDIA, `0x1002` AMD).
pub fn pipeline_made(key: u64, stages: &[(&'static str, &[u8])], no_rt: bool, vendor_id: u32) {
    dump_wanted(stages);
    {
        let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        static LOG: OnceLock<bool> = OnceLock::new();
        let log = *LOG.get_or_init(|| {
            crate::envx::var("STRATA_LOG_PROGRAM_NAMES").is_ok_and(|v| v.trim() == "1")
        });
        for &(stage, b) in stages.iter().filter(|(_, b)| !b.is_empty()) {
            if let Some(n) = crate::cull_first::program_name(b) {
                let t = title_hash(b);
                names.entry(t).or_insert_with(|| {
                    if log {
                        crate::crash::log_line(&format!("program name: {stage} {t:016x} {n}"));
                    }
                    n.to_string()
                });
            }
        }
    }
    // The culling chain is never left out: a skipped reset or cull leaves the
    // indirect mesh draws with zero counts.
    let chain = crate::cull_first::pipeline_made(key, stages);
    if !on() {
        return;
    }
    let named: Vec<(&'static str, u64)> = stages
        .iter()
        .filter(|(_, b)| !b.is_empty())
        .map(|&(s, b)| (s, title_hash(b)))
        .collect();
    let skip = skip_set(no_rt, vendor_id);
    let hit = named
        .iter()
        .find(|(_, h)| skip.contains(h) && !crate::shader_replace::has_replacement(*h))
        .copied()
        .or_else(|| {
            let i = stages
                .iter()
                .position(|(st, b)| *st == "compute" && ray_resolve_left_out(b, no_rt))?;
            Some(("compute", title_hash(stages[i].1)))
        })
        .filter(|_| !chain);
    with(|s| {
        if let Some((stage, hash)) = hit
            && s.skipped.insert(key)
        {
            let name = stages
                .iter()
                .find(|(st, b)| *st == stage && !b.is_empty())
                .and_then(|(_, b)| crate::cull_first::program_name(b))
                .unwrap_or("?");
            crate::crash::log_line(&format!(
                "hang guard: pipeline left out ({stage} shader {hash:016x} {name})"
            ));
        }
        s.stages.insert(key, named);
    });
}

/// Pipeline `key`'s compute shader was translated to SPIR-V hashing to
/// `spirv_hash`: remembers its title hash for [`title_of_spirv`].
pub fn note_spirv(key: u64, spirv_hash: u64) {
    crate::cull_first::translated(key, spirv_hash);
    with(|s| {
        let title = s
            .stages
            .get(&key)
            .and_then(|st| st.iter().find(|(stage, _)| *stage == "compute"))
            .map(|&(_, h)| h);
        if let Some(h) = title {
            s.titles.insert(spirv_hash, h);
        }
    });
}

/// The title hash (victory's naming) of the compute shader translated to
/// `spirv_hash`, if known.
pub fn title_of_spirv(spirv_hash: u64) -> Option<u64> {
    with(|s| s.titles.get(&spirv_hash).copied())
}

/// Whether a translated compute/graphics SPIR-V hash is known to hang on non-RT
/// GPUs (e.g. Polaris/RX 580) and should be skipped before dispatch.
pub fn spirv_skipped(spirv_hash: u64, no_rt: bool) -> bool {
    if !on()
        || !no_rt
        || crate::envx::var("STRATA_RX580_SKIP").is_ok_and(|v| v.trim() == "0")
        || strata_gpu::cull_first::waits(spirv_hash)
    {
        return false;
    }
    matches!(
        spirv_hash,
        0x6240_622d_2584_21b8
            | 0x05a9_5f2c_bfae_6158
            | 0x05ba_01af_ec96_29cd
            | 0xa9d4_1ab3_a795_8502
            | 0x3bf7_3f95_b913_2969
            | 0x96ca_a756_7ffe_5615
            // Last bound before two separate RX 580 device losses after the
            // legal screen (runA 6.4 s, run G3 8.0 s GPU waits, then lost).
            | 0x4fbe_5caf_7b77_c0cc
    )
}

/// Whether draws and dispatches of pipeline `key` are left out. Notes the
/// first bind of every other pipeline for [`device_lost`].
pub fn bind(key: u64) -> bool {
    if !on() {
        return false;
    }
    with(|s| {
        if s.skipped.contains(&key) {
            return true;
        }
        if s.bound.insert(key) {
            let now = Instant::now();
            let stages = s.stages.get(&key).cloned().unwrap_or_default();
            for (stage, hash) in stages {
                if s.recent.len() >= KEPT {
                    s.recent.pop_front();
                }
                s.recent.push_back((now, stage, hash));
            }
        }
        false
    })
}

/// The hang line for `recent`: shaders first bound within [`NEW_FOR`] of the
/// newest first bind.
fn hang_line(recent: &VecDeque<(Instant, &'static str, u64)>, unix: u64) -> Option<String> {
    let newest = recent.back()?.0;
    let mut seen = HashSet::new();
    let words: Vec<String> = recent
        .iter()
        .rev()
        .take_while(|(t, _, _)| newest.duration_since(*t) <= NEW_FOR)
        .filter(|(_, _, h)| seen.insert(*h))
        .map(|(_, stage, h)| format!("{stage}:{h:016x}"))
        .collect();
    // Written even when too many to leave out ([`banned`] skips it): the
    // file is the record of the hangs.
    (!words.is_empty()).then(|| format!("hang {unix} {}", words.join(" ")))
}

/// The GPU device was lost: once, writes the shaders new just before it to
/// the hang file. Only `try_lock`s: the caller may be a crashing thread.
pub fn device_lost() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if !on() || DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    let Ok(state) = STATE.try_lock() else {
        return;
    };
    let Some(state) = state.as_ref() else {
        return;
    };
    let unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let Some(line) = hang_line(&state.recent, unix) else {
        return;
    };
    let Some(path) = file() else {
        return;
    };
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let translator = strata_shader::cache::COMPILER_SOURCE_HASH;
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let (needs_newline, needs_header) = append_prefix_for(&existing, translator);
    use std::io::Write;
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| {
            if needs_newline {
                writeln!(f)?;
            }
            if needs_header {
                writeln!(f, "translator {translator}")?;
            }
            writeln!(f, "{line}")
        });
    crate::crash::log_line(&match written {
        Ok(()) => format!(
            "hang guard: wrote {} (left out from the next start): {line}",
            path.display()
        ),
        Err(e) => format!("hang guard: could not write {}: {e}", path.display()),
    });
}

/// Container names by title hash, as pipelines are made.
static NAMES: std::sync::Mutex<std::collections::BTreeMap<u64, String>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The container name of the program with title hash `t`, once a pipeline
/// was made from it.
pub fn name_of_title(t: u64) -> Option<String> {
    NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&t)
        .cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_shaders_as_victory_does() {
        // victory: blake3(bytes).to_hex()[..16].
        let hex = blake3::hash(b"shader").to_hex()[..16].to_owned();
        assert_eq!(format!("{:016x}", title_hash(b"shader")), hex);
    }

    #[test]
    fn ray_hit_shading_is_known_by_name() {
        for (name, is) in [
            (
                "ped_standard_lod_cutout:CS_RaytracingResolve_ae7b7f3c",
                true,
            ),
            ("CS_RaytracingResolve_14a87528", true),
            ("indirect_light_probes:CS_Primary_Shade_e186f854", false),
            ("tiled_lighting:CS_GenerateMaterialMasks_5305082e", false),
        ] {
            let blob = format!("DXBC\0{name}_Wrapped\0");
            assert_eq!(shades_ray_hits(blob.as_bytes()), is, "{name}");
        }
    }

    #[test]
    fn built_in_lists_parse() {
        let n: usize = RX580_LISTS.iter().map(|l| hashes(l).count()).sum();
        assert!(n >= 15, "{n}");
        for core_ps in [
            0x2aa0_6caf_cc9b_e3ea, // PS_PostFXFootage_Screen
            0xe85a_af54_ee79_1f05, // PS_Bink
            0x618a_9eb5_1df0_501d, // PS_Blit
            0xc387_8e7e_ee5a_e6e5, // PS_PostFXFootage_Normal
        ] {
            assert!(
                !RX580_LISTS.iter().any(|l| hashes(l).any(|h| h == core_ps)),
                "core shader {core_ps:016x} must not be skipped by default"
            );
            assert!(
                hashes(RX580_KILLFX_LIST).any(|h| h == core_ps),
                "opt-in killfx list should retain {core_ps:016x}"
            );
        }
        let quality: usize = RX580_QUALITY_LISTS.iter().map(|l| hashes(l).count()).sum();
        assert!(quality >= 100, "{quality}");
    }

    const TEST_HASH: &str = "0123456789abcdef";

    fn banned(text: &str) -> HashSet<u64> {
        let tagged = format!("translator {TEST_HASH}\n{text}");
        banned_for(&tagged, TEST_HASH).0
    }

    #[test]
    fn stale_and_legacy_hang_records_are_ignored() {
        let text = "\
hang 1 compute:0000000000000001
hang 2 pixel:0000000000000002
translator deadbeef00000000
hang 3 compute:0000000000000003
hang 4 pixel:0000000000000004
translator 0123456789abcdef
hang 5 compute:0000000000000005
hang 6 pixel:0000000000000004
translator deadbeef00000000
hang 7 compute:0000000000000007
translator 0123456789abcdef
hang 8 pixel:0000000000000008
hang 9 pixel:0000000000000008
";
        let (active, ignored) = banned_for(text, TEST_HASH);
        assert_eq!(ignored, 5, "2 legacy + 3 old-translator lines ignored");
        assert!(active.contains(&0x05));
        assert!(active.contains(&0x08));
        assert!(!active.contains(&0x01));
        assert!(!active.contains(&0x03));
        assert!(
            !active.contains(&0x04),
            "pixel shader with 1 old + 1 new hang must not be banned"
        );
        assert!(!active.contains(&0x07));
    }

    #[test]
    fn append_prefix_tracks_last_translator_header() {
        assert_eq!(append_prefix_for("", TEST_HASH), (false, true));
        assert_eq!(
            append_prefix_for("hang 1 compute:0000000000000001\n", TEST_HASH),
            (false, true)
        );
        assert_eq!(
            append_prefix_for("translator deadbeef00000000\nhang 1 compute:1", TEST_HASH),
            (true, true)
        );
        assert_eq!(
            append_prefix_for(
                &format!("translator {TEST_HASH}\nhang 1 compute:1\n"),
                TEST_HASH
            ),
            (false, false)
        );
        assert_eq!(
            append_prefix_for(
                &format!("translator {TEST_HASH}\nhang 1 compute:1\ntranslator deadbeef00000000\n"),
                TEST_HASH
            ),
            (false, true)
        );
    }

    #[test]
    fn a_pixel_shader_needs_two_hangs() {
        let one = "hang 1 compute:00000000000000aa pixel:00000000000000bb\n";
        let b = banned(one);
        assert!(b.contains(&0xaa) && !b.contains(&0xbb));
        let two = format!("{one}hang 2 pixel:00000000000000bb\n");
        assert!(banned(&two).contains(&0xbb));
    }

    #[test]
    fn a_hang_naming_many_shaders_leaves_none_out() {
        let many =
            "hang 1 vertex:00000000000000a1 vertex:00000000000000a2 compute:00000000000000a3\n";
        assert!(banned(many).is_empty());
        let again = format!(
            "{many}hang 2 vertex:00000000000000a2 pixel:00000000000000b1 compute:00000000000000a3\n"
        );
        let b = banned(&again);
        assert!(
            b.contains(&0xa3) && !b.contains(&0xa2) && b.len() == 1,
            "{b:x?}"
        );
    }

    #[test]
    fn a_huge_first_frame_burst_never_bans_the_scene() {
        let shaders: String = (1u64..=20)
            .map(|i| format!("compute:{i:016x}"))
            .collect::<Vec<_>>()
            .join(" ");
        let two_bursts = format!("hang 1 {shaders}\nhang 2 {shaders}\n");
        assert!(banned(&two_bursts).is_empty());
    }

    #[test]
    fn a_hang_names_what_was_new_just_before() {
        let t0 = Instant::now();
        let mut recent = VecDeque::new();
        recent.push_back((t0, "compute", 1u64));
        recent.push_back((t0 + Duration::from_secs(10), "vertex", 2));
        recent.push_back((t0 + Duration::from_secs(12), "pixel", 3));
        let line = hang_line(&recent, 7).unwrap();
        assert_eq!(
            line,
            "hang 7 pixel:0000000000000003 vertex:0000000000000002"
        );
    }
}
