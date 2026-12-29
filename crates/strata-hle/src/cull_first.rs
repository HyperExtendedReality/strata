//! Which of the title's programs make up its culling chain, by the name its shader
//! container carries. Each frame the title builds a depth pyramid
//! (`CS_InitDepthPyramid3x3`, `CS_DepthPyramid2`/`4`, `PS_DownsampleMinDepth`),
//! resets its counts (`CS_InitBatchCullDispatchArgs`, `CS_BatchCullInitArgs`,
//! `CS_InitTotalCulledMeshlets`, `CS_ClearCulledMeshletOffsets`,
//! `CS_AllocBatchCSCullOutput`) and culls (`CS_BatchCullMeshlets` and its forms,
//! `CS_Visibility`, `CS_CullMaskPass`) into the counts its indirect mesh dispatches
//! read. Pipelines of these are never left out by the hang guard, and the GPU side
//! builds them on the title's thread (`strata_gpu::cull_first`).

use std::collections::HashSet;
use std::sync::Mutex;

/// Latest Hi-Z depth pyramid published by the title's depth-pyramid pass,
/// consumed by `virtual_geometry` (`tri_select.slang`) for conservative occlusion culling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HizPyramid {
    pub bda: u64,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub reversed_z: bool,
}

static LATEST_HIZ: Mutex<HizPyramid> = Mutex::new(HizPyramid {
    bda: 0,
    width: 0,
    height: 0,
    mips: 0,
    reversed_z: true,
});

/// Publishes the latest Hi-Z depth pyramid BDA and dimensions for occlusion culling.
pub fn set_latest_hiz(hiz: HizPyramid) {
    *LATEST_HIZ.lock().unwrap_or_else(|e| e.into_inner()) = hiz;
}

/// Returns the latest published Hi-Z depth pyramid, if valid.
pub fn latest_hiz() -> Option<HizPyramid> {
    let h = *LATEST_HIZ.lock().unwrap_or_else(|e| e.into_inner());
    (h.bda != 0 && h.width > 0 && h.height > 0 && h.mips > 0).then_some(h)
}

/// Pipeline keys with a culling-chain program.
static KEYS: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// The compute or pixel program name of each pipeline key, then of each
/// translated SPIR-V hash (diagnostics: `STRATA_BIND_TRACE`).
static NAMES: Mutex<Option<std::collections::HashMap<u64, String>>> = Mutex::new(None);
static SPIRV_NAMES: Mutex<Option<std::collections::HashMap<u64, String>>> = Mutex::new(None);

/// The SPIR-V hash of the program that culls lit windows far away.
static WINDOW_CULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether what follows a dispatch of `spirv_hash` waits for it though the title
/// orders nothing: it writes the list and the draw arguments of the lit
/// windows, and buildings' windows flickered at night on AMD cards without it.
pub fn is_followed_by_a_wait(spirv_hash: u64) -> bool {
    spirv_hash != 0 && WINDOW_CULL.load(std::sync::atomic::Ordering::Relaxed) == spirv_hash
}

/// The program name of the compute or pixel shader translated to
/// `spirv_hash`, if its container carries one.
pub fn name_of_spirv(spirv_hash: u64) -> Option<String> {
    SPIRV_NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&spirv_hash)
        .cloned()
}

/// The program name a shader container carries (`group:Name_hash`, ending
/// in `_Wrapped` in the container).
pub fn program_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let at = container.windows(END.len()).position(|w| w == END)?;
    let start = container[..at]
        .iter()
        .rposition(|&b| !(b.is_ascii_alphanumeric() || b == b'_' || b == b':'))
        .map_or(0, |i| i + 1);
    (at - start >= 4)
        .then(|| std::str::from_utf8(&container[start..at]).ok())
        .flatten()
}

/// A program name without its group (`group:`) and hash suffix (`_445ed429`).
fn bare(name: &str) -> &str {
    let name = name.rsplit(':').next().unwrap_or(name);
    match name.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) => {
            head
        }
        _ => name,
    }
}

/// Whether the program named `name` builds the depth pyramid, resets the
/// culling's counts or culls.
pub fn in_chain(name: &str) -> bool {
    let n = bare(name);
    let has = |s: &str| n.contains(s);
    has("DepthPyramid")
        || has("DownsampleMinDepth")
        || has("HiZ")
        || has("Hiz")
        || has("BatchCull")
        || has("CullMeshlets")
        || has("CulledMeshlet")
        || has("BatchCSCull")
        || has("BatchNoCull")
        || has("CullMaskPass")
        || n == "CS_Visibility"
}

/// Whether a `stage` shader with `container` is part of the chain
/// (compute and pixel programs only).
pub fn of_container(stage: &str, container: &[u8]) -> bool {
    matches!(stage, "compute" | "pixel") && program_name(container).is_some_and(in_chain)
}

/// Whether a pixel program named `name` bakes something once. A bake draw left
/// out while its pipeline is built is lost for good, so it is waited for as
/// the chain's are.
///
/// The tables lighting reads for good (the environment BRDFs, area lights,
/// hair's phase function, thin films) are drawn once as well: "dropped once,
/// these targets stay zeroed (black skin, crushed interiors)".
pub fn bakes(name: &str) -> bool {
    let n = bare(name);
    [
        "Bake",
        "DecorationBlend",
        "IntegrateEnvBRDF",
        "AreaLightIlluminance",
        "AnisotropicPhaseFunction",
        "SpectralIntegration",
    ]
    .iter()
    .any(|p| n.contains(p))
}

/// How a pipeline's draws behave while it is translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// Left out after a moment, as what is drawn anew each frame may be.
    Little,
    /// Shadows and depth-only passes: some seconds.
    Some,
    /// What is written once, and the culling chain: until it is there.
    Full,
}

/// Pipelines that draw shadows or depth alone ([`Wait::Some`]).
static DEPTH: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Pipelines that write something once ([`bakes`]).
static ONCE: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Pipelines of the programs a run is to save draws of
/// ([`crate::draw_capture::is_wanted`]), and what those were translated to.
static WANTED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
static WANTED_SPIRV: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

/// Whether draws of the program translated to `spirv_hash` are to be saved.
pub(crate) fn is_wanted(spirv_hash: u64) -> bool {
    holds(&WANTED_SPIRV, spirv_hash)
}

/// What each pipeline was translated to, for one translated before
/// [`pipeline_made`] named it: another thread may be that quick.
static HASHES: Mutex<Option<std::collections::HashMap<u64, Vec<u64>>>> = Mutex::new(None);

fn holds(set: &Mutex<Option<HashSet<u64>>>, key: u64) -> bool {
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&key))
}

fn add(set: &Mutex<Option<HashSet<u64>>>, key: u64) {
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(key);
}

/// How long work with pipeline `key` waits for its translation.
pub fn wait(key: u64) -> Wait {
    if is_chain(key) {
        Wait::Full
    } else if holds(&DEPTH, key) {
        Wait::Some
    } else {
        Wait::Little
    }
}

/// Whether pipeline `key` writes something the title makes once.
pub fn writes_once(key: u64) -> bool {
    holds(&ONCE, key)
}

/// Pipeline `key` has no colour target.
pub fn depth_only(key: u64) {
    add(&DEPTH, key);
}

/// The compute or pixel program name of pipeline `key`.
pub fn name_of_key(key: u64) -> Option<String> {
    NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&key)
        .cloned()
}

/// Pipeline `key` was made from `stages`: remembers it when one of them
/// is in the chain (or a bake, waited for the same way), and says so.
pub fn pipeline_made(key: u64, stages: &[(&'static str, &[u8])]) -> bool {
    let once = stages
        .iter()
        .any(|&(s, b)| s == "pixel" && program_name(b).is_some_and(bakes));
    let chain = once || stages.iter().any(|&(s, b)| of_container(s, b));
    if once {
        add(&ONCE, key);
    }
    if stages.iter().any(|&(s, b)| {
        s != "compute" && program_name(b).is_some_and(|n| bare(n).contains("Shadow"))
    }) {
        add(&DEPTH, key);
    }
    if let Some(name) = stages
        .iter()
        .filter(|(s, _)| matches!(*s, "compute" | "pixel"))
        .find_map(|&(_, b)| program_name(b))
    {
        NAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(key, name.to_string());
    }
    if stages
        .iter()
        .any(|(_, b)| crate::draw_capture::is_wanted(b))
    {
        add(&WANTED, key);
    }
    if chain {
        KEYS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(key);
    }
    let before = HASHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key).cloned());
    for hash in before.into_iter().flatten() {
        name_and_mark(key, hash);
    }
    chain
}

/// Whether pipeline `key` has a culling-chain program.
pub fn is_chain(key: u64) -> bool {
    KEYS.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&key))
}

/// Pipeline `key` was translated to SPIR-V (its compute or pixel shader)
/// hashing to `spirv_hash`: a chain pipeline's is waited for on the GPU.
pub fn translated(key: u64, spirv_hash: u64) {
    HASHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .entry(key)
        .or_default()
        .push(spirv_hash);
    name_and_mark(key, spirv_hash);
}

/// The compute pass that stands in for pipeline `key`'s mesh shader was
/// translated to `spirv_hash`: a bake's is waited for like its pixel shader.
pub fn expansion_translated(key: u64, spirv_hash: u64) {
    if is_chain(key) {
        strata_gpu::cull_first::mark(spirv_hash);
    }
}

fn name_and_mark(key: u64, spirv_hash: u64) {
    if let Some(name) = name_of_key(key) {
        if bare(&name) == "CS_DistanceWindowEmissivesCulling" {
            WINDOW_CULL.store(spirv_hash, std::sync::atomic::Ordering::Relaxed);
        }
        SPIRV_NAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(spirv_hash, name);
    }
    if is_chain(key) {
        strata_gpu::cull_first::mark(spirv_hash);
    }
    if holds(&WANTED, key) {
        add(&WANTED_SPIRV, spirv_hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_programs_are_waited_for() {
        assert!(bakes("characters:PS_BakeDecorations_1a2b3c4d"));
        assert!(bakes("brdf:PS_IntegrateEnvBRDF_ThinFilm_e4d137db"));
        assert!(!bakes("deferred:PS_DeferredTextured_c5fd36bb"));
        let key = 0xbac3_0001;
        assert!(pipeline_made(
            key,
            &[(
                "pixel",
                b"\0characters:PS_BakeDecorations_1a2b3c4d_Wrapped\0"
            )]
        ));
        assert!(is_chain(key));
        assert!(writes_once(key));
        assert_eq!(wait(key), Wait::Full);
    }

    #[test]
    fn shadows_wait_longer_than_other_draws() {
        let (named, bare, colour) = (0xbac3_0002, 0xbac3_0003, 0xbac3_0004);
        pipeline_made(
            named,
            &[("mesh", b"\0s:MS_CascadeShadows_00112233_Wrapped\0")],
        );
        depth_only(bare);
        pipeline_made(colour, &[("pixel", b"\0d:PS_Textured_00112233_Wrapped\0")]);
        assert_eq!(wait(named), Wait::Some);
        assert_eq!(wait(bare), Wait::Some);
        assert_eq!(wait(colour), Wait::Little);
        assert!(!writes_once(named));
    }

    #[test]
    fn a_pipeline_translated_before_it_is_named_is_marked() {
        let key = 0xbac3_0005;
        translated(key, 0xfeed_0005);
        assert!(!strata_gpu::cull_first::waits(0xfeed_0005));
        pipeline_made(
            key,
            &[("pixel", b"\0c:PS_BakeDecorations_0001_1a2b3c4d_Wrapped\0")],
        );
        assert!(strata_gpu::cull_first::waits(0xfeed_0005));
        assert!(name_of_spirv(0xfeed_0005).is_some());
    }

    #[test]
    fn names_are_read_from_the_container() {
        assert_eq!(
            program_name(b"\0\x01billboard_nobump:CS_RaytracingResolve_a56bfb9c_Wrapped\0"),
            Some("billboard_nobump:CS_RaytracingResolve_a56bfb9c")
        );
        assert_eq!(program_name(b"nothing here"), None);
    }

    #[test]
    fn the_chain_is_known_by_name() {
        for n in [
            "CS_InitDepthPyramid3x3",
            "PS_DownsampleMinDepth",
            "CS_InitBatchCullDispatchArgs",
            "CS_BatchCullInitArgs",
            "x:CS_BatchCullMeshlets_Prev_deadbeef",
            "CS_Tree_BatchCull",
            "CS_Visibility",
            "CS_CullMaskPass",
        ] {
            assert!(in_chain(n), "{n}");
        }
        for n in ["CS_RaytracingResolve", "PS_Textured", "CS_VisibilityBuffer"] {
            assert!(!in_chain(n), "{n}");
        }
        assert!(of_container(
            "compute",
            b"a:CS_Tree_BatchCull_0123abcd_Wrapped"
        ));
        assert!(!of_container(
            "vertex",
            b"a:CS_Tree_BatchCull_0123abcd_Wrapped"
        ));
    }

    #[test]
    fn chain_pipelines_are_remembered() {
        assert!(pipeline_made(
            77,
            &[("compute", b"g:CS_BatchCullInitArgs_00112233_Wrapped")]
        ));
        assert!(is_chain(77));
        assert!(!pipeline_made(
            78,
            &[("compute", b"g:CS_Other_00112233_Wrapped")]
        ));
        assert!(!is_chain(78));
    }
}
