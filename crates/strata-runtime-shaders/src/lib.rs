//! Precompiled Slang runtime shaders (SPIR-V 1.6 with PhysicalStorageBuffer).

/// Compiler version string recorded at build time from `slangc`.
pub const SLANGC_VERSION: &str = env!("STRATA_SLANGC_VERSION");
/// Compiler flags recorded at build time for reproducible Slang -> SPIR-V builds.
pub const SLANGC_FLAGS: &str = env!("STRATA_SLANGC_FLAGS");
/// Build provenance: compiler name and version, options, and per shader its
/// entry point, stage and every transitively included source with a
/// content hash (relative paths only, no timestamps).
pub const SLANG_BUILD_MANIFEST: &str =
    include_str!(concat!(env!("OUT_DIR"), "/slang_manifest.txt"));
/// FNV-1a 64 of [`SLANG_BUILD_MANIFEST`], for quick provenance comparison.
pub const SLANG_BUILD_MANIFEST_HASH: &str = env!("STRATA_SLANG_MANIFEST_HASH");

pub const DIRTY_HASH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dirty_hash.spv"));
pub const CARD_BACK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/card_back.spv"));
pub const CARD_BACK_PICK_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/card_back_pick.spv"));
pub const CARD_BACK_MERGE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/card_back_merge.spv"));
pub const MIRROR_DIFF_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mirror_diff.spv"));
pub const DETILE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv"));
/// Console-layout detile/retile through a per-element offset table
/// (`table_retile.slang`).
pub const TABLE_RETILE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/table_retile.spv"));
/// Texture copies between two layouts of title memory by a table of offsets.
pub const COPY_ELEMENTS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/copy_elements.spv"));
pub const BVH_ORACLE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bvh_oracle.spv"));
pub const RAY_PROBE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ray_probe.spv"));
/// BMA Mapping stage (3x3 tile convolution over sampled BVH paths).
pub const BMA_MAPPING_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bma_mapping.spv"));
pub const CLAMP_INDIRECT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/clamp_indirect.spv"));
pub const CLAMP_DISPATCH_INDIRECT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/clamp_dispatch_indirect.spv"));
/// Moves the triangles left together (`tri_gather.slang`).
pub const TRI_GATHER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tri_gather.spv"));
/// Takes out triangles that touch no pixel (`tri_select.slang`).
pub const TRI_SELECT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tri_select.spv"));
pub const TEX_CONVERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tex_convert.spv"));
pub const MIP_GEN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mip_gen.spv"));
pub const MSAA_RESOLVE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/msaa_resolve.spv"));
pub const CHUNK_DIRTY_HASH_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/chunk_dirty_hash.spv"));
pub const SCATTER_UPLOAD_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/scatter_upload.spv"));
pub const SCATTER_COPY_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scatter_copy.spv"));
pub const RECT_EXPAND_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rect_expand.spv"));
pub const AMBIENT_CLAMP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ambient_clamp.spv"));
/// The passes of `light_field.slang`, in the order of its FIELD_PASS.
pub const LIGHT_FIELD_SPV: [&[u8]; 11] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/field_clear.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_picture.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_remembered.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_cells.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_leaf.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_coarsen.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_join.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_top.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_back.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_finer.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/field_leave.spv")),
];
/// The passes of `light_trace.slang`, in the order of its LIGHT_PASS.
pub const LIGHT_TRACE_SPV: [&[u8]; 8] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/light_far.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_finest.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_coarser.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_cascade.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_join.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_beams.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_proof.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/light_spread.spv")),
];
/// The passes of `cortao.slang`, in the order of its CORTAO_PASS.
pub const CORTAO_SPV: [&[u8]; 3] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/cortao_depths.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/cortao_look.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/cortao_filter.spv")),
];
pub const AMBIENT_FALLBACK_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ambient_fallback.spv"));
pub const REFLECTION_LIMIT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/reflection_limit.spv"));
pub const OVERLAY_HUD_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/overlay_hud.spv"));
pub const BCPACK_DECODE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bcpack_decode.spv"));
/// Edge-adaptive spatial upscale (`upscale.slang`).
pub const UPSCALE_EASU_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/upscale_easu.spv"));
/// Contrast-limited sharpening (`upscale.slang`).
pub const UPSCALE_RCAS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/upscale_rcas.spv"));
/// 9-tap (3x3) FidelityFX CAS with hue-preserving < 0.28 shadow lift (`cas_9tap.slang`).
pub const CAS_9TAP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cas_9tap.spv"));
pub const FRAME_INTERPOLATE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/frame_interpolate.spv"));
pub const COMPOSE_VS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/compose_vs.spv"));
pub const COMPOSE_FS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/compose_fs.spv"));
pub const HDR_TO_SDR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hdr_to_sdr.spv"));
pub const PRESENT_BLIT_VS_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/present_blit_vs.spv"));
pub const PRESENT_BLIT_FS_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/present_blit_fs.spv"));
pub const DEPTH24_CONVERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/depth24_convert.spv"));
pub const RGB9E5_PACK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rgb9e5_pack.spv"));
pub const MESH_INDIRECT_TASK_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/mesh_indirect_task.spv"));
pub const UPSCALE_BILINEAR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/upscale_bilinear.spv"));
/// Fused U-Net GPU denoiser (`oidn_denoise.slang`).
pub const OIDN_DENOISE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oidn_denoise.spv"));
/// OIDN 3-style kernel-prediction temporal denoiser & 1x-3x supersampler (`oidn_temporal.slang`).
pub const OIDN_TEMPORAL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oidn_temporal.spv"));
/// Cascaded spatial-hash surface cache GI (`surface_cache.slang`).
pub const SURFACE_CACHE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/surface_cache.spv"));

/// Minimal SPIR-V push-constant block reflector: returns `(total_bytes, member_offsets)`
/// for the `PushConstant` `OpVariable` in a compiled SPIR-V module. Returns
/// `None` for unsupported member types (including arrays and nested structs)
/// or malformed input; this is not a general SPIR-V validator.
pub fn reflect_push_constant_layout(spv_bytes: &[u8]) -> Option<(u32, Vec<u32>)> {
    use std::collections::HashMap;
    if spv_bytes.len() < 20 || !spv_bytes.len().is_multiple_of(4) {
        return None;
    }
    let words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if words[0] != 0x0723_0203 {
        return None;
    }

    // SPIR-V opcodes
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_VARIABLE: u16 = 59;
    const OP_MEMBER_DECORATE: u16 = 72;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
    const DECORATION_OFFSET: u32 = 35;

    let mut type_sizes: HashMap<u32, u32> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut push_const_ptr_ty: Option<u32> = None;

    let mut i = 5usize;
    while i < words.len() {
        let word = words[i];
        let wc = (word >> 16) as usize;
        let op = (word & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return None;
        }
        let inst = &words[i..i + wc];
        match op {
            OP_TYPE_INT | OP_TYPE_FLOAT if wc >= 3 => {
                type_sizes.insert(inst[1], inst[2] / 8);
            }
            OP_TYPE_VECTOR if wc >= 4 => {
                if let Some(&elem) = type_sizes.get(&inst[2]) {
                    type_sizes.insert(inst[1], elem.checked_mul(inst[3])?);
                }
            }
            OP_TYPE_STRUCT if wc >= 2 => {
                struct_members.insert(inst[1], inst[2..].to_vec());
            }
            OP_TYPE_POINTER if wc >= 4 => {
                ptr_pointee.insert(inst[1], inst[3]);
                // PhysicalStorageBuffer pointer (5349) is 64-bit (8 bytes)
                if inst[2] == 5349 {
                    type_sizes.insert(inst[1], 8);
                }
            }
            OP_VARIABLE if wc >= 4 && inst[3] == STORAGE_CLASS_PUSH_CONSTANT => {
                push_const_ptr_ty = Some(inst[1]);
            }
            OP_MEMBER_DECORATE if wc >= 5 && inst[3] == DECORATION_OFFSET => {
                member_offsets.insert((inst[1], inst[2]), inst[4]);
            }
            _ => {}
        }
        i += wc;
    }

    let struct_ty = *ptr_pointee.get(&push_const_ptr_ty?)?;
    let members = struct_members.get(&struct_ty)?;
    let mut offsets = Vec::with_capacity(members.len());
    let mut max_end = 0u32;
    for (idx, &mty) in members.iter().enumerate() {
        let off = *member_offsets.get(&(struct_ty, idx as u32))?;
        offsets.push(off);
        let sz = *type_sizes.get(&mty)?;
        max_end = max_end.max(off.checked_add(sz)?);
    }
    Some((max_end, offsets))
}

/// Descriptor `(set, binding)` pairs a SPIR-V module declares, sorted. The
/// BDA-only internal passes must declare none: their host wrappers bind
/// nothing but push constants.
pub fn reflect_descriptor_bindings(spv_bytes: &[u8]) -> Option<Vec<(u32, u32)>> {
    use std::collections::BTreeMap;
    if spv_bytes.len() < 20 || !spv_bytes.len().is_multiple_of(4) {
        return None;
    }
    let words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if words[0] != 0x0723_0203 {
        return None;
    }
    const OP_DECORATE: u16 = 71;
    const DECORATION_BINDING: u32 = 33;
    const DECORATION_DESCRIPTOR_SET: u32 = 34;
    let mut sets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return None;
        }
        let inst = &words[i..i + wc];
        if op == OP_DECORATE && wc >= 4 {
            match inst[2] {
                DECORATION_BINDING => {
                    bindings.insert(inst[1], inst[3]);
                }
                DECORATION_DESCRIPTOR_SET => {
                    sets.insert(inst[1], inst[3]);
                }
                _ => {}
            }
        }
        i += wc;
    }
    // A set without a binding is just as incomplete as a binding without a
    // set. Ignoring it could falsely certify a BDA-only shader as descriptor-free.
    if sets.len() != bindings.len() || sets.keys().any(|id| !bindings.contains_key(id)) {
        return None;
    }
    let mut out: Vec<(u32, u32)> = bindings
        .iter()
        .map(|(id, &binding)| Some((*sets.get(id)?, binding)))
        .collect::<Option<_>>()?;
    out.sort_unstable();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflection_rejects_invalid_and_unsupported_layouts() {
        fn bytes(words: &[u32]) -> Vec<u8> {
            words.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
        let header = [0x0723_0203, 0x0001_0600, 0, 20, 0];
        let mut invalid = header.to_vec();
        invalid[0] = 0;
        assert_eq!(reflect_descriptor_bindings(&bytes(&invalid)), None);
        assert_eq!(reflect_push_constant_layout(&bytes(&invalid)), None);

        let mut truncated = header.to_vec();
        truncated.push((4 << 16) | 71);
        assert_eq!(reflect_descriptor_bindings(&bytes(&truncated)), None);
        assert_eq!(reflect_push_constant_layout(&bytes(&truncated)), None);

        // An array needs ArrayStride-aware sizing; do not guess its size.
        let mut array = header.to_vec();
        array.extend([0x0004_0015, 1, 32, 0]); // OpTypeInt
        array.extend([0x0004_001c, 2, 1, 3]); // OpTypeArray
        array.extend([0x0003_001e, 4, 2]); // OpTypeStruct
        array.extend([0x0004_0020, 5, 9, 4]); // OpTypePointer
        array.extend([0x0004_003b, 5, 6, 9]); // OpVariable
        array.extend([0x0005_0048, 4, 0, 35, 0]); // Offset
        assert_eq!(reflect_push_constant_layout(&bytes(&array)), None);

        let mut missing_set = header.to_vec();
        missing_set.extend([0x0004_0047, 1, 33, 0]); // Binding without DescriptorSet
        assert_eq!(reflect_descriptor_bindings(&bytes(&missing_set)), None);

        let mut missing_binding = header.to_vec();
        missing_binding.extend([0x0004_0047, 1, 34, 0]); // DescriptorSet without Binding
        assert_eq!(reflect_descriptor_bindings(&bytes(&missing_binding)), None);

        let mut mismatched_ids = header.to_vec();
        mismatched_ids.extend([0x0004_0047, 1, 34, 0]);
        mismatched_ids.extend([0x0004_0047, 2, 33, 0]);
        assert_eq!(reflect_descriptor_bindings(&bytes(&mismatched_ids)), None);
    }

    fn assert_valid_spv_header(name: &str, bytes: &[u8]) {
        assert!(
            bytes.len() >= 20 && bytes.len().is_multiple_of(4),
            "{name} invalid length"
        );
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(magic, 0x0723_0203, "{name} bad SPIR-V magic");
        if std::env::var_os("STRATA_REQUIRE_SPIRV_VAL").is_some() {
            let path = std::env::temp_dir()
                .join(format!("strata-slang-{}-{name}.spv", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            // ComputeRunner enables scalarBlockLayout for Slang's natural BDA layout.
            let result = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "--scalar-block-layout"])
                .arg(&path)
                .output();
            let _ = std::fs::remove_file(&path);
            let result = result.expect("spirv-val is required");
            assert!(
                result.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }

    #[test]
    fn all_slang_shaders_compiled_to_spirv() {
        assert_valid_spv_header("dirty_hash", DIRTY_HASH_SPV);
        assert_valid_spv_header("mirror_diff", MIRROR_DIFF_SPV);
        assert_valid_spv_header("card_back", CARD_BACK_SPV);
        assert_valid_spv_header("card_back_pick", CARD_BACK_PICK_SPV);
        assert_valid_spv_header("card_back_merge", CARD_BACK_MERGE_SPV);
        assert_valid_spv_header("detile", DETILE_SPV);
        assert_valid_spv_header("table_retile", TABLE_RETILE_SPV);
        assert_valid_spv_header("copy_elements", COPY_ELEMENTS_SPV);
        assert_valid_spv_header("bvh_oracle", BVH_ORACLE_SPV);
        assert_valid_spv_header("ray_probe", RAY_PROBE_SPV);
        assert_valid_spv_header("bma_mapping", BMA_MAPPING_SPV);
        assert_valid_spv_header("clamp_indirect", CLAMP_INDIRECT_SPV);
        assert_valid_spv_header("clamp_dispatch_indirect", CLAMP_DISPATCH_INDIRECT_SPV);
        assert_valid_spv_header("tex_convert", TEX_CONVERT_SPV);
        assert_valid_spv_header("mip_gen", MIP_GEN_SPV);
        assert_valid_spv_header("msaa_resolve", MSAA_RESOLVE_SPV);
        assert_valid_spv_header("chunk_dirty_hash", CHUNK_DIRTY_HASH_SPV);
        assert_valid_spv_header("scatter_upload", SCATTER_UPLOAD_SPV);
        assert_valid_spv_header("rect_expand", RECT_EXPAND_SPV);
        assert_valid_spv_header("ambient_clamp", AMBIENT_CLAMP_SPV);
        assert_valid_spv_header("ambient_fallback", AMBIENT_FALLBACK_SPV);
        for spv in LIGHT_FIELD_SPV {
            assert_valid_spv_header("light_field", spv);
            let (size, _) = reflect_push_constant_layout(spv).expect("light_field push constants");
            assert_eq!(size, 104);
        }
        for spv in LIGHT_TRACE_SPV.into_iter().chain(CORTAO_SPV) {
            assert_valid_spv_header("light_trace", spv);
        }
        assert_valid_spv_header("reflection_limit", REFLECTION_LIMIT_SPV);
        assert_valid_spv_header("upscale_easu", UPSCALE_EASU_SPV);
        assert_valid_spv_header("upscale_rcas", UPSCALE_RCAS_SPV);
        assert_valid_spv_header("cas_9tap", CAS_9TAP_SPV);
        assert_valid_spv_header("frame_interpolate", FRAME_INTERPOLATE_SPV);
        assert_valid_spv_header("overlay_hud", OVERLAY_HUD_SPV);
        assert_valid_spv_header("bcpack_decode", BCPACK_DECODE_SPV);
        assert_valid_spv_header("compose_vs", COMPOSE_VS_SPV);
        assert_valid_spv_header("compose_fs", COMPOSE_FS_SPV);
        assert_valid_spv_header("hdr_to_sdr", HDR_TO_SDR_SPV);
        assert_valid_spv_header("present_blit_vs", PRESENT_BLIT_VS_SPV);
        assert_valid_spv_header("present_blit_fs", PRESENT_BLIT_FS_SPV);
        assert_valid_spv_header("depth24_convert", DEPTH24_CONVERT_SPV);
        assert_valid_spv_header("rgb9e5_pack", RGB9E5_PACK_SPV);
        assert_valid_spv_header("mesh_indirect_task", MESH_INDIRECT_TASK_SPV);
        assert_valid_spv_header("upscale_bilinear", UPSCALE_BILINEAR_SPV);
    }

    #[test]
    fn build_manifest_records_compiler_options_and_transitive_sources() {
        assert!(SLANG_BUILD_MANIFEST.contains(&format!("flags {SLANGC_FLAGS}")));
        assert!(SLANG_BUILD_MANIFEST.contains(&format!("version {SLANGC_VERSION}")));
        assert_eq!(
            SLANG_BUILD_MANIFEST
                .matches(
                    "
shader "
                )
                .count(),
            65
        );
        let detile = SLANG_BUILD_MANIFEST
            .split(
                "
shader ",
            )
            .find(|s| s.starts_with("detile.slang"))
            .expect("detile entry");
        assert!(detile.contains("source detile.slang "), "{detile}");
        assert!(detile.contains("source common.slang "), "{detile}");
        assert!(!SLANG_BUILD_MANIFEST.contains(":\\") && !SLANG_BUILD_MANIFEST.contains("/home/"));
        assert_eq!(SLANG_BUILD_MANIFEST_HASH.len(), 16);
    }

    #[test]
    fn bda_only_passes_declare_no_descriptor_bindings() {
        let light = LIGHT_TRACE_SPV
            .iter()
            .chain(&CORTAO_SPV)
            .map(|&spv| ("light_trace", spv));
        let field = LIGHT_FIELD_SPV.iter().map(|&spv| ("light_field", spv));
        for (name, spv) in light.chain(field).chain([
            ("dirty_hash", DIRTY_HASH_SPV),
            ("mirror_diff", MIRROR_DIFF_SPV),
            ("card_back", CARD_BACK_SPV),
            ("card_back_pick", CARD_BACK_PICK_SPV),
            ("card_back_merge", CARD_BACK_MERGE_SPV),
            ("detile", DETILE_SPV),
            ("table_retile", TABLE_RETILE_SPV),
            ("copy_elements", COPY_ELEMENTS_SPV),
            ("bvh_oracle", BVH_ORACLE_SPV),
            ("ray_probe", RAY_PROBE_SPV),
            ("bma_mapping", BMA_MAPPING_SPV),
            ("clamp_indirect", CLAMP_INDIRECT_SPV),
            ("clamp_dispatch_indirect", CLAMP_DISPATCH_INDIRECT_SPV),
            ("tri_gather", TRI_GATHER_SPV),
            ("tri_select", TRI_SELECT_SPV),
            ("tex_convert", TEX_CONVERT_SPV),
            ("mip_gen", MIP_GEN_SPV),
            ("msaa_resolve", MSAA_RESOLVE_SPV),
            ("bcpack_decode", BCPACK_DECODE_SPV),
            ("chunk_dirty_hash", CHUNK_DIRTY_HASH_SPV),
            ("scatter_upload", SCATTER_UPLOAD_SPV),
            ("rect_expand", RECT_EXPAND_SPV),
            ("ambient_clamp", AMBIENT_CLAMP_SPV),
            ("ambient_fallback", AMBIENT_FALLBACK_SPV),
            ("reflection_limit", REFLECTION_LIMIT_SPV),
            ("overlay_hud", OVERLAY_HUD_SPV),
            ("cas_9tap", CAS_9TAP_SPV),
            ("upscale_easu", UPSCALE_EASU_SPV),
            ("upscale_rcas", UPSCALE_RCAS_SPV),
            ("upscale_bilinear", UPSCALE_BILINEAR_SPV),
            ("frame_interpolate", FRAME_INTERPOLATE_SPV),
            ("hdr_to_sdr", HDR_TO_SDR_SPV),
            ("present_blit_vs", PRESENT_BLIT_VS_SPV),
            ("present_blit_fs", PRESENT_BLIT_FS_SPV),
            ("compose_vs", COMPOSE_VS_SPV),
            ("depth24_convert", DEPTH24_CONVERT_SPV),
            ("rgb9e5_pack", RGB9E5_PACK_SPV),
            ("mesh_indirect_task", MESH_INDIRECT_TASK_SPV),
        ]) {
            assert_eq!(
                reflect_descriptor_bindings(spv),
                Some(Vec::new()),
                "{name} declares descriptor bindings its host wrapper never binds"
            );
        }
        assert_eq!(
            reflect_descriptor_bindings(COMPOSE_FS_SPV),
            Some(vec![(0, 0)]),
            "compose_fs must declare binding (0, 0)"
        );
    }

    #[test]
    fn reflected_push_constant_abi_matches_host_structs() {
        assert!(!SLANGC_FLAGS.is_empty());
        // detile.slang: DetilePush { u64 src, u64 dst, u32 w, u32 h, u32 bpp, u32 swizzle } = 32B
        let (detile_sz, detile_offs) = reflect_push_constant_layout(DETILE_SPV)
            .expect("detile.spv must expose PushConstant struct");
        assert_eq!(detile_sz, 32, "DetilePush size mismatch");
        assert_eq!(detile_offs, vec![0, 8, 16, 20, 24, 28]);

        // msaa_resolve.slang: MsaaResolvePush { u64 src, u64 dst, u32 w, u32 h, u32 samples, u32 mode } = 32B
        let (msaa_sz, msaa_offs) = reflect_push_constant_layout(MSAA_RESOLVE_SPV)
            .expect("msaa_resolve.spv must expose PushConstant struct");
        assert_eq!(msaa_sz, 32, "MsaaResolvePush size mismatch");
        assert_eq!(msaa_offs, vec![0, 8, 16, 20, 24, 28]);

        // bcpack_decode.slang: BcPackDecodePush { u64 ep, u64 ix, u64 dst, u32 count, u32 bytes, u32 fmt, u32 pad } = 40B
        let (bc_sz, bc_offs) = reflect_push_constant_layout(BCPACK_DECODE_SPV)
            .expect("bcpack_decode.spv must expose PushConstant struct");
        assert_eq!(bc_sz, 40, "BcPackDecodePush size mismatch");
        assert_eq!(bc_offs, vec![0, 8, 16, 24, 28, 32, 36]);

        // ambient_fallback.slang: 7x u64 (56B) + 18x u32/f32 (72B) = 128B (the RX 580's limit)
        let (af_sz, af_offs) = reflect_push_constant_layout(AMBIENT_FALLBACK_SPV)
            .expect("ambient_fallback.spv must expose PushConstant struct");
        assert_eq!(af_sz, 128, "AmbientFallbackPush size mismatch");
        assert_eq!(
            af_offs,
            vec![
                0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96,
                100, 104, 112, 120
            ]
        );

        for spv in LIGHT_TRACE_SPV.into_iter().chain(CORTAO_SPV) {
            let laid = reflect_push_constant_layout(spv).expect("light_trace push constants");
            assert_eq!(laid, (af_sz, af_offs.clone()));
        }

        // tri_gather.slang: 4x u64 + 4x u32 = 48B (virtual_geometry.rs)
        let laid = reflect_push_constant_layout(TRI_GATHER_SPV).expect("tri_gather push constants");
        assert_eq!(laid, (48, vec![0, 8, 16, 24, 32, 36, 40, 44]));

        // tri_select.slang: 4x u64 + float4 + 4x u32 + u64 + 2x u32 + u64 + 4x u32 = 104B (virtual_geometry.rs)
        let laid = reflect_push_constant_layout(TRI_SELECT_SPV).expect("tri_select push constants");
        assert_eq!(
            laid,
            (
                104,
                vec![
                    0, 8, 16, 24, 32, 48, 52, 56, 60, 64, 72, 76, 80, 88, 92, 96, 100
                ]
            )
        );

        // clamp_dispatch_indirect.slang: 3x u64 + 6x u32 + 3x u64 + 4x u32 = 88B (gpu_clamp_indirect, mesh_stream.rs)
        let (cdi_sz, cdi_offs) = reflect_push_constant_layout(CLAMP_DISPATCH_INDIRECT_SPV)
            .expect("clamp_dispatch_indirect.spv must expose PushConstant struct");
        assert_eq!(cdi_sz, 88, "ClampIndirectPush size mismatch");
        assert_eq!(
            cdi_offs,
            vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84]
        );

        // clamp_indirect.slang: u64 + u32 = 12B
        let (ci_sz, ci_offs) = reflect_push_constant_layout(CLAMP_INDIRECT_SPV)
            .expect("clamp_indirect.spv must expose PushConstant struct");
        assert_eq!(ci_sz, 12, "ClampPush size mismatch");
        assert_eq!(ci_offs, vec![0, 8]);

        // table_retile.slang: 3x u64 + 2x u32 = 32B
        let (tr_sz, tr_offs) = reflect_push_constant_layout(TABLE_RETILE_SPV)
            .expect("table_retile.spv must expose PushConstant struct");
        assert_eq!(tr_sz, 32, "TableRetilePush size mismatch");
        assert_eq!(tr_offs, vec![0, 8, 16, 24, 28]);

        // ambient_clamp.slang: u64 + 2x u32 + 2x f32 + 2x u32 = 32B
        let (ac_sz, ac_offs) = reflect_push_constant_layout(AMBIENT_CLAMP_SPV)
            .expect("ambient_clamp.spv must expose PushConstant struct");
        assert_eq!(ac_sz, 32, "AmbientClampPush size mismatch");
        assert_eq!(ac_offs, vec![0, 8, 12, 16, 20, 24, 28]);

        // overlay_hud.slang: 2x u64 + 6x u32 + 3x f32 + u32 = 56B
        let (oh_sz, oh_offs) = reflect_push_constant_layout(OVERLAY_HUD_SPV)
            .expect("overlay_hud.spv must expose PushConstant struct");
        assert_eq!(oh_sz, 56, "OverlayHudPush size mismatch");
        assert_eq!(oh_offs, vec![0, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52]);

        // upscale_easu/rcas.slang: 2x u64 + 4x u32 + f32 + u32 = 40B
        for (name, spv) in [
            ("upscale_easu", UPSCALE_EASU_SPV),
            ("upscale_rcas", UPSCALE_RCAS_SPV),
        ] {
            let (sz, offs) = reflect_push_constant_layout(spv)
                .unwrap_or_else(|| panic!("{name}.spv must expose PushConstant struct"));
            assert_eq!(sz, 40, "{name} UpscalePush size mismatch");
            assert_eq!(offs, vec![0, 8, 16, 20, 24, 28, 32, 36]);
        }

        // cas_9tap.slang: 2x u64 + 2x u32 + 2x f32 = 32B
        let (cas_sz, cas_offs) = reflect_push_constant_layout(CAS_9TAP_SPV)
            .expect("cas_9tap.spv must expose PushConstant struct");
        assert_eq!(cas_sz, 32, "Cas9TapPush size mismatch");
        assert_eq!(cas_offs, vec![0, 8, 16, 20, 24, 28]);

        // scatter_upload.slang: 2x u64 + 4x u32 = 32B
        let (su_sz, su_offs) = reflect_push_constant_layout(SCATTER_UPLOAD_SPV)
            .expect("scatter_upload.spv must expose PushConstant struct");
        assert_eq!(su_sz, 32, "ScatterUploadPush size mismatch");
        assert_eq!(su_offs, vec![0, 8, 16, 20, 24, 28]);

        // chunk_dirty_hash.slang: 3x u64 + u32 = 28B
        let (cdh_sz, cdh_offs) = reflect_push_constant_layout(CHUNK_DIRTY_HASH_SPV)
            .expect("chunk_dirty_hash.spv must expose PushConstant struct");
        assert_eq!(cdh_sz, 28, "ChunkDirtyHashPush size mismatch");
        assert_eq!(cdh_offs, vec![0, 8, 16, 24]);

        // rect_expand.slang: 2x u64 + 2x u32 = 24B
        let (re_sz, re_offs) = reflect_push_constant_layout(RECT_EXPAND_SPV)
            .expect("rect_expand.spv must expose PushConstant struct");
        assert_eq!(re_sz, 24, "RectExpandPush size mismatch");
        assert_eq!(re_offs, vec![0, 8, 16, 20]);
    }
}
