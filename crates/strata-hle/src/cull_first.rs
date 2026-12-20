//! Which of the title's programs make up its culling chain, by the name
//! its shader container carries (vodka `larp-gpu/src/cullfirst.rs`, from
//! DILIH's `cullwatch`). Each frame the title builds a depth pyramid
//! (`CS_InitDepthPyramid3x3`, `CS_DepthPyramid2`/`4`,
//! `PS_DownsampleMinDepth`), resets its counts (`CS_InitBatchCullDispatchArgs`,
//! `CS_BatchCullInitArgs`, `CS_InitTotalCulledMeshlets`,
//! `CS_ClearCulledMeshletOffsets`, `CS_AllocBatchCSCullOutput`) and culls
//! (`CS_BatchCullMeshlets` and its forms, `CS_Visibility`,
//! `CS_CullMaskPass`) into the counts its indirect mesh dispatches read.
//! Pipelines of these are never left out by the hang guard, and the GPU
//! side builds them on the title's thread (`strata_gpu::cull_first`).

use std::collections::HashSet;
use std::sync::Mutex;

/// Pipeline keys with a culling-chain program.
static KEYS: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// The compute or pixel program name of each pipeline key, then of each
/// translated SPIR-V hash (diagnostics: `STRATA_BIND_TRACE`).
static NAMES: Mutex<Option<std::collections::HashMap<u64, String>>> = Mutex::new(None);
static SPIRV_NAMES: Mutex<Option<std::collections::HashMap<u64, String>>> = Mutex::new(None);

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

/// Whether a pixel program named `name` bakes something once (vodka
/// `draw.rs` `BAKE_PIXEL_SHADERS`: the decoration bake draws a character's
/// skin while it loads). A bake draw left out while its pipeline is built
/// is lost for good (vodka `Pending::lasting`), so it is waited for as the
/// chain's are.
pub fn bakes(name: &str) -> bool {
    bare(name).contains("Bake")
}

/// Pipeline `key` was made from `stages`: remembers it when one of them
/// is in the chain (or a bake, waited for the same way), and says so.
pub fn pipeline_made(key: u64, stages: &[(&'static str, &[u8])]) -> bool {
    let chain = stages.iter().any(|&(s, b)| {
        of_container(s, b) || (s == "pixel" && program_name(b).is_some_and(bakes))
    });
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
    if chain {
        KEYS.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(key);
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
    let name = NAMES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key).cloned());
    if let Some(name) = name {
        SPIRV_NAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(spirv_hash, name);
    }
    if is_chain(key) {
        strata_gpu::cull_first::mark(spirv_hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_programs_are_waited_for() {
        assert!(bakes("characters:PS_BakeDecorations_1a2b3c4d"));
        assert!(!bakes("deferred:PS_DeferredTextured_c5fd36bb"));
        let key = 0xbac3_0001;
        assert!(pipeline_made(
            key,
            &[("pixel", b"\0characters:PS_BakeDecorations_1a2b3c4d_Wrapped\0")]
        ));
        assert!(is_chain(key));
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
