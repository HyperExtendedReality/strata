//! Hang guard: shaders that hang the GPU are left out from the next start,
//! and shaders known to hang a card or to show nothing on it are left out
//! from the first. Ported from victory-rx580 (`victory-gpu/src/hang_guard.rs`
//! and its `rx580/skip` lists, GPL-3.0-or-later).
//!
//! Shaders are named as victory names them: the first 16 hex digits of the
//! BLAKE3 hash of the shader blob the title passes to pipeline creation, so
//! victory's lists apply as they are.
//!
//! When the device is lost, the shaders whose pipelines were first bound in
//! the 5 s before the last first bind are written to `hang_guard.txt`, one
//! line a hang: `hang <unix seconds> <stage>:<hash> ...` (a hang right after
//! something new is drawn is most likely that new thing). At start the file
//! is read: a vertex, mesh or compute shader named once is left out, a pixel
//! shader (shared by many pipelines) only when two hangs name it. Deleting
//! the file brings them all back. victory also narrows a hang to the lists
//! the card stopped in from D3D12 breadcrumbs; Strata's Vulkan device has
//! none on this driver, so the time window alone decides.
//!
//! Switches: `STRATA_HANG_GUARD=0` turns it off; `STRATA_HANG_GUARD_FILE`
//! puts the file elsewhere (default `%LOCALAPPDATA%\strata\hang_guard.txt`);
//! `STRATA_SKIP_FILE=<path>` adds a list of hashes (victory's format: one
//! 16-digit hex hash a line, `#` comments); `STRATA_RX580_SKIP=0` keeps the
//! built-in lists off (on by default on GPUs without hardware ray tracing).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long before the last first bind a first bind still counts as new.
const NEW_FOR: Duration = Duration::from_secs(5);
/// First binds kept.
const KEPT: usize = 4096;

/// victory-rx580's default groups (`run_rx580.ps1`): ray-tracing passes a
/// card without ray tracing gains nothing from (`bvhskin`, `sptrace`,
/// `sprays`, `spfilter`, `spinject`), and the effect drawn when someone dies
/// (`killfx`), named before its RX 580 GPU hangs.
const RX580_LISTS: [&str; 10] = [
    include_str!("../data/rx580_skip/skip_bvhskin.txt"),
    include_str!("../data/rx580_skip/skip_sptrace.txt"),
    include_str!("../data/rx580_skip/skip_sprays.txt"),
    include_str!("../data/rx580_skip/skip_spfilter.txt"),
    include_str!("../data/rx580_skip/skip_spinject.txt"),
    include_str!("../data/rx580_skip/skip_killfx.txt"),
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

/// Returns `true` when RX 580 RT skip lists are active (and `STRATA_FORCE_BVH_BUILD != 1`),
/// allowing `BuildAccel` / `CopyAccel` CPU BVH builds to be skipped.
pub fn rx580_rt_skipped() -> bool {
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| {
        !cfg!(test)
            && on()
            && !crate::envx::var("STRATA_RX580_SKIP").is_ok_and(|v| v.trim() == "0")
            && !crate::envx::var("STRATA_FORCE_BVH_BUILD").is_ok_and(|v| v.trim() == "1")
    })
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

/// Hashes named by the hang file: a pixel shader needs two hangs; a hang
/// naming more than [`MAX_NAMED`] shaders leaves none out by itself, but a
/// shader two such hangs both name is left out (two hangs at the same
/// first in-game frame, runs before 217 and 219, named 8 shaders in common
/// out of 72 and 26).
fn banned(text: &str) -> HashSet<u64> {
    let mut wide: HashMap<u64, u32> = HashMap::new();
    for line in text
        .lines()
        .filter(|l| l.starts_with("hang "))
        .filter(|l| l.split_whitespace().count() - 2 > MAX_NAMED)
    {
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
    for line in text
        .lines()
        .filter(|l| l.starts_with("hang "))
        .filter(|l| l.split_whitespace().count() - 2 <= MAX_NAMED)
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
    counts
        .into_iter()
        .filter(|&((pixel, _), n)| n >= if pixel { 2 } else { 1 })
        .map(|((_, h), _)| h)
        .chain(wide.into_iter().filter(|&(_, n)| n >= 2).map(|(h, _)| h))
        .collect()
}

/// Every hash left out: built-in lists (when `no_rt`), the skip file and the
/// hang file. Read once, at the first pipeline.
fn skip_set(no_rt: bool) -> &'static HashSet<u64> {
    static SET: OnceLock<HashSet<u64>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut set = HashSet::new();
        let builtin = no_rt && crate::envx::var("STRATA_RX580_SKIP").map_or(true, |v| v.trim() != "0");
        if builtin {
            for list in RX580_LISTS {
                set.extend(hashes(list));
            }
        }
        let mut from_file = 0;
        if let Ok(path) = crate::envx::var("STRATA_SKIP_FILE")
            && let Ok(text) = std::fs::read_to_string(path.trim())
        {
            let before = set.len();
            set.extend(hashes(&text));
            from_file = set.len() - before;
        }
        let mut from_hangs = 0;
        if let Some(text) = file().and_then(|p| std::fs::read_to_string(p).ok()) {
            let before = set.len();
            set.extend(banned(&text));
            from_hangs = set.len() - before;
        }
        crate::crash::log_line(&format!(
            "hang guard: {} shaders left out ({} built-in for GPUs without ray tracing, {from_file} from STRATA_SKIP_FILE, {from_hangs} from earlier GPU hangs)",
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
    if wanted.is_empty() {
        return;
    }
    for &(stage, blob) in stages {
        if blob.is_empty() {
            continue;
        }
        let hash = title_hash(blob);
        if !wanted.contains(&hash) {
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
pub fn pipeline_made(key: u64, stages: &[(&'static str, &[u8])], no_rt: bool) {
    dump_wanted(stages);
    if !on() {
        return;
    }
    let named: Vec<(&'static str, u64)> = stages
        .iter()
        .filter(|(_, b)| !b.is_empty())
        .map(|&(s, b)| (s, title_hash(b)))
        .collect();
    let skip = skip_set(no_rt);
    let hit = named
        .iter()
        .find(|(_, h)| skip.contains(h) && !crate::shader_replace::has_replacement(*h))
        .copied();
    with(|s| {
        if let Some((stage, hash)) = hit
            && s.skipped.insert(key)
        {
            crate::crash::log_line(&format!(
                "hang guard: pipeline left out ({stage} shader {hash:016x})"
            ));
        }
        s.stages.insert(key, named);
    });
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
    use std::io::Write;
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| writeln!(f, "{line}"));
    crate::crash::log_line(&match written {
        Ok(()) => format!(
            "hang guard: wrote {} (left out from the next start): {line}",
            path.display()
        ),
        Err(e) => format!("hang guard: could not write {}: {e}", path.display()),
    });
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
    fn built_in_lists_parse() {
        let n: usize = RX580_LISTS.iter().map(|l| hashes(l).count()).sum();
        assert!(n >= 19, "{n}");
        assert!(
            RX580_LISTS
                .iter()
                .any(|l| hashes(l).any(|h| h == 0x2aa0_6caf_cc9b_e3ea))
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
