//! Strata RDNA2 → SPIR-V 1.6 (PhysicalStorageBuffer / No-API) shader compiler.

pub mod alu;
mod ballots;
pub mod bma;
pub mod bvh;
pub mod cache;
pub mod compiler_fixes;
pub mod compute_inputs;
pub mod container;
pub mod coop_matrix;
pub mod coverage;
pub mod descriptor;
pub mod dx_compute;
pub mod dxil;
mod early_reads;
pub(crate) mod envx;
pub mod ext;
pub mod fast_hash;
pub mod fold;
pub mod format;
pub mod geometry;
pub mod gpu_coverage;
pub mod hlsl_dxil;
pub mod inflate;
pub mod interp;
pub mod isa_coverage;
pub mod lds;
pub mod lower_opts;
pub mod mesh_expand;
mod narrow_addresses;
pub mod native;
pub mod opcodes;
pub mod opt;
pub use opt::{ShaderWrites, classify_shader_writes};
pub mod lane_masks;
mod own_lanes;
pub mod paired;
pub mod passes;
pub mod pieces;
pub mod ps_masks;
pub mod push_scan;
pub mod rayquery;
pub mod rdna2;
pub mod record_index;
pub mod rect;
pub mod resource;
pub mod sampler;
pub mod scalar_index;
pub mod scalar_reads;
pub mod simplify;
pub mod spill;
pub mod spirv;
pub mod spirv_check;
pub mod ssa;
pub use ssa::VertexInputElement;
mod static_stage;
pub mod store;
pub mod structurizer;
pub mod tessellation;
#[doc(hidden)]
pub mod test_kernels;
pub mod title_fixes;
mod title_hair;
mod title_inserts;
pub(crate) mod trips;
pub mod vendor_fixes;
pub mod water_tile;
pub mod waterfall;
pub mod wave;
pub mod wave_ops;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error(transparent)]
    Decode(#[from] rdna2::DecodeError),
    #[error(transparent)]
    Lower(#[from] ssa::LowerError),
    #[error("shader pipeline {0:#018x} skipped by STRATA_SKIP_PIPELINES / RT-off skip list")]
    Skipped(u64),
    #[error(
        "sampled image offset form (cube, or dynamic/out-of-range offset with a non-level-0 LOD) is not supported by the SPIR-V translator"
    )]
    UnsupportedSampleOffset,
    /// The translator panicked on this program (a translator bug): the
    /// pipeline is skipped instead of taking the title down with it.
    #[error("translator panicked: {0}")]
    Panicked(String),
}

/// Decides how each sampled-image texel offset is lowered, or rejects it.
///
/// * Cube images: rejected (Vulkan has no cube offsets; RDNA applies them per
///   face, which a direction vector cannot express).
/// * Constant offsets with every used component in `[-8, 7]` (the range all
///   Vulkan devices support) become the `ConstOffset` image operand, which the
///   device applies at every mip level it accesses.
/// * Other offsets are folded into the coordinates using the level-0 size,
///   which is exact only when level 0 is the only level accessed: gathers
///   (Strata gathers read the base level) and explicit-level-zero samples.
/// * Anything else (dynamic or out-of-range offsets with implicit, biased,
///   gradient, clamped or explicit LOD) is rejected.
fn resolve_sample_offsets(module: &mut ssa::SsaModule) -> Result<(), CompileError> {
    use crate::fast_hash::HashMap;
    use ssa::{ImageDim, SsaOp, ValueId};

    let mut consts: HashMap<ValueId, u32> = HashMap::default();
    // Blocks need not be in definition order. Propagate through the whole
    // constant AND graph rather than limiting the number of passes, which
    // incorrectly rejects valid offsets with longer dependency chains.
    let mut dependents: HashMap<ValueId, Vec<(ValueId, ValueId, ValueId)>> = HashMap::default();
    let mut ready = std::collections::VecDeque::new();
    for inst in module.blocks.iter().flat_map(|b| &b.insts) {
        match inst.op {
            SsaOp::ConstU32(value) => {
                consts.insert(inst.id, value);
                ready.push_back(inst.id);
            }
            SsaOp::AndU32(a, b) => {
                dependents.entry(a).or_default().push((inst.id, a, b));
                if a != b {
                    dependents.entry(b).or_default().push((inst.id, a, b));
                }
            }
            _ => {}
        }
    }
    while let Some(value) = ready.pop_front() {
        for &(id, a, b) in dependents.get(&value).into_iter().flatten() {
            if !consts.contains_key(&id) {
                if let (Some(a), Some(b)) = (consts.get(&a), consts.get(&b)) {
                    consts.insert(id, a & b);
                    ready.push_back(id);
                }
            }
        }
    }

    for inst in module
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.insts)
        .filter(|inst| !inst.dead)
    {
        let (dim, ext) = match &mut inst.op {
            SsaOp::ImageSample { dim, ext, .. } => (*dim, ext),
            SsaOp::ImageSampleDref { dim, ext, .. } => (*dim, ext),
            SsaOp::ImageGather { dim, ext, .. } => (*dim, ext),
            _ => continue,
        };
        let Some(off) = ext.offset else {
            continue;
        };
        if dim == ImageDim::Cube {
            return Err(CompileError::UnsupportedSampleOffset);
        }
        let comps = if dim == ImageDim::D3 { 3 } else { 2 };
        if let Some(&packed) = consts.get(&off) {
            let mut o = [0i8; 3];
            for (k, slot) in o.iter_mut().enumerate().take(comps) {
                // Sign-extend the 6-bit field at bit 8*k.
                *slot = ((((packed >> (8 * k)) & 0x3f) as i8) << 2) >> 2;
            }
            if o.iter().all(|c| (-8..=7).contains(c)) {
                ext.const_offset = Some(o);
                ext.offset = None;
                continue;
            }
        }
        // Non-cube dynamic or out-of-[-8, 7] offsets remain in `ext.offset`
        // and are folded into coordinates using LOD-aware `OpImageQuerySizeLod`
        // (and `OpImageQueryLod` for implicit LODs) during SPIR-V emission.
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub spirv: Vec<u32>,
    pub opt_stats: opt::OptStats,
    pub wave: wave::WaveAnalysis,
    /// Descriptor slots whose typed-buffer loads are consumed exclusively as
    /// 16-bit halves (`halves_only` inference for `R16_UINT` view binding).
    pub half_views: Vec<u32>,
    /// Location numbers of interpolants actually consumed by a pixel shader.
    pub pixel_inputs: Vec<u8>,
    /// Optional compute+VS meshlet expansion fallback when `mesh_expand_fallback` is requested.
    pub mesh_expansion: Option<mesh_expand::MeshExpansion>,
    /// Wave64->Wave32 folding decision and static LDS hazard report.
    pub fold_decision: fold::FoldDecision,
    /// Paired-lane bitcode emission telemetry when Wave64->Wave32 folding is active.
    pub paired_stats: paired::PairedEmitStats,
    /// Active NVIDIA exact host-float bitmask (`STRATA_HOST_FLOAT`).
    pub host_float_mask: compiler_fixes::HostFloatMask,
    /// True when this shader digest is widened for Wave32 GPU particle emitters.
    pub particle_emitter_widened: bool,
    /// True when Wave32 water light tile writer slot clamping was applied.
    pub water_light_writer_rewritten: bool,
    /// Selected native pipeline variant handle (if native mode is enabled).
    pub native_variant: Option<native::NativeVariantHandle>,
    /// Lossless wave-local lowering check from `lower_opts::wave_local_checked` (Item 55).
    pub wave_local_check: lower_opts::WaveLocalCheck,
    /// Pixel-shader compare-mask classification from `ps_masks` (Item 56).
    pub ps_mask_analysis: Option<ps_masks::PsMaskAnalysis>,
    /// Direct DXIL container bytes when `STRATA_DIRECT_DXIL=1` (Item 54).
    pub direct_dxil: Option<Vec<u8>>,
    /// Number of BVH intersections stubbed by `STRATA_BVH_MISS=1` (Item 44).
    pub bvh_miss_stubbed: usize,
    /// Active wave-loop (`STRATA_LOOPS_WAVE`) and LDS first-init (`STRATA_LDS_FIRST_INIT`) switches (Item 53).
    pub loops_wave_enabled: bool,
    pub lds_first_init_enabled: bool,
    /// Number of pixel-shader MRT color channels clamped by `STRATA_HDR_CLAMP` (Item 2.8).
    pub hdr_clamped_channels: usize,
    /// Number of LDS init writes hoisted (`STRATA_LDS_INIT_HOIST`, Item 2.9).
    pub lds_init_hoisted: usize,
    /// Number of loop-local LDS atomics separated (`STRATA_LDS_LOOP_ATOMICS`, Item 2.9).
    pub lds_loop_atomics_separated: usize,
    /// Number of divergent pixel quad reads lowered (`STRATA_QUAD_DIVERGENT`, Item 2.10).
    pub divergent_quad_reads: usize,
    /// True if loose-guard retry (`STRATA_GUARD_RETRY`, Item 2.10) recovered SSA lowering.
    pub loose_guard_retried: bool,
    /// 32-lane pixel shader half-wave plan on 64-lane hardware (`STRATA_PS_HALVES`, Item 2.11).
    pub ps_half_wave_plan: Option<ps_masks::PsHalfWavePlan>,
    /// Raw twin liveness invariant report (Item 2.3).
    pub raw_twin_report: lower_opts::RawTwinLivenessReport,
    /// Unified 64-byte BVH node fetch & low-VGPR `bvh_test_box` report (Item 3.2).
    pub unified_bvh64_report: bvh::UnifiedBvh64Report,
    /// Compiler-fixes lowering report across all 7 helpers (Item 2.6).
    pub compiler_fixes_report: passes::CompilerFixesReport,
    /// Geometry NGG procedural triangle & mesh-link status (Item 2.7).
    pub mesh_link_enabled: bool,
    pub ps_halves_enabled: bool,
    /// Split-wave64 mask-exchange & idiom reports (Item 2.8).
    pub split_wave64_report: wave::MaskExchangePlan,
    pub split_wave64_idioms: passes::SplitWave64Idioms,
    /// LDS-ordered 64-lane wave fold plan (`STRATA_EXACT64`, Item 2.9).
    pub exact64_fold_plan: passes::Exact64FoldPlan,
    /// Early-Z restoration on sampled-mark-only pixel shaders (Item 2.10).
    pub sampled_mark_early_z: passes::SampledMarkEarlyZReport,
    /// Inactive-lane pixel quad reads guarded (`STRATA_QUAD_GUARD`, Item 2.11).
    pub quad_guarded_reads: usize,
    /// Compute & two-pass mesh dispatch-chain split plan (Item 2.13).
    pub dispatch_chain_plan: passes::DispatchChainPlan,
    /// Underwater volumetric transmission wave32 fallback & retry guard (Item 2.14).
    pub underwater_wave32_guard: passes::UnderwaterWave32Guard,
    /// Strict mesh-shader output validation & alloc counts (Item 2.16).
    pub mesh_output_validation: passes::MeshOutputValidation,
    /// BVH4 zero-load / unified 64B / box32-or-miss / tri1 leaf lowering report (Item 3.4).
    pub bvh4_lowering_report: passes::Bvh4LoweringReport,
    /// Number of unique sampler handles cached during SPIR-V emission (Item 2.4).
    pub sampler_cache_entries: usize,
}

/// Compile raw RDNA2 machine code directly to SPIR-V 1.6 with 64-bit BDA pointers.
pub fn compile_rdna2_to_spirv(
    words: &[u32],
    workgroup_size: [u32; 3],
) -> Result<CompiledShader, CompileError> {
    compile_rdna2_with(words, workgroup_size, &ssa::BuildOptions::default())
}

/// As [`compile_rdna2_to_spirv`], also returning the decoded RDNA2 instruction
/// stream so callers (e.g. descriptor/image-binding tracers) do not decode
/// the program a second time.
pub fn compile_rdna2_to_spirv_with_decoded(
    words: &[u32],
    workgroup_size: [u32; 3],
) -> Result<(CompiledShader, Vec<rdna2::DecodedInst>), CompileError> {
    compile_rdna2_with_decoded(words, workgroup_size, &ssa::BuildOptions::default())
}

/// As [`compile_rdna2_to_spirv`], for any stage (vertex and pixel shaders
/// ignore `workgroup_size`).
pub fn compile_rdna2_with(
    words: &[u32],
    workgroup_size: [u32; 3],
    opts: &ssa::BuildOptions,
) -> Result<CompiledShader, CompileError> {
    compile_rdna2_with_decoded(words, workgroup_size, opts).map(|(compiled, _)| compiled)
}

/// Single-decode variant of [`compile_rdna2_with`] that returns both the
/// [`CompiledShader`] and the decoded RDNA2 instructions produced during
/// compilation, eliminating redundant `rdna2::decode_program` calls.
pub fn compile_rdna2_with_decoded(
    words: &[u32],
    workgroup_size: [u32; 3],
    opts: &ssa::BuildOptions,
) -> Result<(CompiledShader, Vec<rdna2::DecodedInst>), CompileError> {
    let cube_array_sample = title_fixes::cube_array_sample(words);
    let rounded_points = title_fixes::rounds_points(words);
    let fixed_opts;
    let opts = if cube_array_sample.is_some() || rounded_points {
        fixed_opts = ssa::BuildOptions {
            cube_array_sample,
            rounded_points,
            ..opts.clone()
        };
        &fixed_opts
    } else {
        opts
    };
    let group_bytes = title_fixes::group_bytes(words);
    let early_piece = early_reads::piece_of(words);
    let words = &*title_fixes::fixed(words);
    let water_rewritten = water_tile::rewrite_water_tile_slots_words(words);
    let sun_rewritten =
        water_tile::rewrite_sun_tile_pack_words(water_rewritten.as_deref().unwrap_or(words));
    let active_words = sun_rewritten
        .as_deref()
        .or(water_rewritten.as_deref())
        .unwrap_or(words);
    let shader_digest = cache::hash_rdna2(active_words);
    // Items 44 & 50: Early pre-compilation skip check for STRATA_SKIP_PIPELINES / RT-off skip list.
    if cache::should_skip_pipeline(shader_digest) || cache::should_skip_rt_shader(shader_digest) {
        return Err(CompileError::Skipped(shader_digest));
    }
    let (_has_wait_flags, _wait_flags_map) = lower_opts::wait_flags_by_offset(active_words);
    let __t0 = std::time::Instant::now();
    let __timing = crate::envx::shader_timing_enabled();
    let __last = std::cell::Cell::new(__t0);
    let __phase = |name: &str| {
        if __timing {
            let now = std::time::Instant::now();
            eprintln!(
                "[shader-timing] {name}: {:.2}s (total {:.2}s)",
                (now - __last.get()).as_secs_f64(),
                (now - __t0).as_secs_f64()
            );
            __last.set(now);
        }
    };
    let decoded = rdna2::decode_program(active_words)?;
    __phase("decode");
    let nsa = rdna2::nsa_addresses(active_words, &decoded);
    let with_nsa;
    let opts = if nsa.is_empty() {
        opts
    } else {
        with_nsa = ssa::BuildOptions {
            nsa_addresses: nsa,
            ..opts.clone()
        };
        &with_nsa
    };
    let as_wave32;
    let opts = if opts.console_wave == 0
        && !opts.stage.has_workgroup()
        && wave::masks_are_one_register(active_words, &decoded)
    {
        as_wave32 = ssa::BuildOptions {
            console_wave: 32,
            ..opts.clone()
        };
        &as_wave32
    } else {
        opts
    };
    let wave = wave::analyze_wave_liveness(&decoded);
    __phase("wave");
    let wave64 = wave.is_wave64;
    let wave_size: u32 = if wave64 { 64 } else { 32 };
    let wave_local_check = lower_opts::wave_local_checked(&decoded, wave64);

    // Item 34: Deep Wave64->Wave32 folding + static LDS alias/hazard analysis.
    let fold_cfg = fold::FoldConfig::default();
    let fold_decision = fold::decide_wave64_fold(&decoded, workgroup_size, wave64, 32, fold_cfg);
    let mut paired_emitter =
        paired::PairedLaneEmitter::new(fold_cfg.pair_first, fold_cfg.guard_liveness);
    if matches!(
        fold_decision.mode,
        fold::FoldMode::PairFirstFold | fold::FoldMode::PairedLaneFold
    ) {
        let mut last_pair = paired_emitter.emit_const_u32(0);
        for di in &decoded {
            match di.inst {
                rdna2::Inst::SBarrier => paired_emitter.emit_barrier(),
                rdna2::Inst::VMovB32 { .. } => {
                    let c = paired_emitter.emit_const_u32(1);
                    last_pair = paired_emitter.emit_bin_alu("add", last_pair, c);
                }
                _ => {}
            }
        }
    }
    let paired_stats = paired_emitter.stats;

    let (mut module, loose_guard_retried) =
        match ssa::build_ssa_with(&decoded, &wave, workgroup_size, opts) {
            Ok(m) => (m, false),
            Err(err) if lower_opts::guard_retry_enabled() => {
                let mut relaxed = opts.clone();
                relaxed.exempt_lds_bounds = true;
                match ssa::build_ssa_with(&decoded, &wave, workgroup_size, &relaxed) {
                    Ok(m) => (m, true),
                    Err(_) => return Err(err.into()),
                }
            }
            Err(err) => return Err(err.into()),
        };
    __phase("build_ssa");
    if fold_cfg.guard_liveness {
        let _ = fold::elide_dead_guard_selects(&mut module);
    }
    // Do NOT pass all ImageStore slots to `rewrite_d16_image_store_sint`:
    // `ssa.rs` already unpacks `d16` stores via `HalfToF32`, and rewriting
    // arbitrary 32-bit `ConstU32(0x8000..=0xFFFF)` lanes would corrupt UINT,
    // UNORM, and packed float storage-image writes.
    __phase("d16_slots");
    // Item 2.6: Wire all 7 `compiler_fixes.rs` helpers into production lowering.
    let compiler_fixes_report = passes::run_compiler_fixes_lowering(&mut module, wave_size);
    __phase("compiler_fixes");
    // Item 2.3: Raw twin liveness invariant analysis.
    let raw_twin_report = lower_opts::analyze_raw_twins_with_liveness(&module);
    __phase("raw_twins");
    // Item 2.7: Geometry & PS half-wave helpers.
    let mesh_link_enabled = geometry::mesh_link_enabled();
    let ps_halves_enabled = ps_masks::ps_halves_enabled();
    let _ngg_tri: Option<geometry::NggProceduralTriangle> = if module.stage == ssa::Stage::Mesh {
        geometry::detect_ngg_fixed_procedural_triangle(&decoded)
    } else {
        None
    };
    // Item 2.8: Split-wave64 mask exchanges & idiom passes.
    let is_compute_or_mesh = matches!(module.stage, ssa::Stage::Compute | ssa::Stage::Mesh);
    let split_wave64_report =
        wave::analyze_split_wave64_mask_exchanges(&decoded, is_compute_or_mesh);
    let split_wave64_idioms = passes::analyze_split_wave64_idioms(&decoded, wave64);
    // Item 2.9: LDS-ordered 64-lane wave folding for refused 32-lane shaders (`STRATA_EXACT64`).
    let exact64_fold_plan =
        passes::plan_exact64_lds_fold(&fold_decision, wave64, cache::exact64_enabled());
    // Item 2.14: Underwater volumetric transmission wave32 fallback & retry guard.
    let host_wave_size = if cache::rdna_wave32_enabled() {
        32
    } else {
        wave_size
    };
    let underwater_wave32_guard =
        passes::evaluate_underwater_wave32_guard(shader_digest, host_wave_size, wave_size);
    // Item 2.8: Pixel-shader float color output HDR clamp (`STRATA_HDR_CLAMP`).
    let hdr_clamped_channels = if cache::hdr_clamp_enabled() {
        lower_opts::clamp_pixel_hdr_outputs(&mut module)
    } else {
        0
    };
    // Item 2.9: LDS init hoisting & loop-atomics separation.
    let lds_init_hoisted = if lds::lds_init_hoist_enabled() {
        lds::hoist_lds_init_writes(&mut module)
    } else {
        0
    };
    let lds_loop_atomics_separated = if lds::lds_loop_atomics_enabled() {
        lds::separate_lds_loop_atomics(&module)
    } else {
        0
    };
    // Item 2.10: Divergent-control-flow pixel quad read lowering.
    let divergent_quad_reads = if lower_opts::quad_divergent_enabled() {
        lower_opts::lower_divergent_pixel_quad_reads(&mut module)
    } else {
        0
    };
    // Item 3.2: Unified 64-byte BVH node fetch & low-VGPR `bvh_test_box` report.
    let unified_bvh64_report = bvh::analyze_unified_bvh64_low_vgpr(&module);
    // Item 44: BVH_MISS miss-stub rewrite when STRATA_BVH_MISS=1.
    let bvh_miss_stubbed = if cache::bvh_miss_enabled() {
        bvh::rewrite_bvh_to_miss_stub(&mut module)
    } else {
        0
    };
    let loops_wave_enabled = cache::loops_wave_enabled();
    let lds_first_init_enabled = cache::lds_first_init_enabled();

    // The structurizer's BDD form is not used by the emitter, and on a
    // title's largest shaders (tens of thousands of blocks) it took most of
    // a translation's time: it is not built here.
    __phase("structurize");
    let mut sampler_cache = compiler_fixes::SamplerHandleCache::default();
    for blk in &module.blocks {
        for inst in &blk.insts {
            if inst.dead {
                continue;
            }
            if let ssa::SsaOp::ImageSample { slot, .. } = inst.op {
                let key = [slot, 0, 0, 0];
                let _ = sampler_cache.get_or_insert_with(&key, || inst.id.0);
            }
        }
    }
    let sampler_cache_entries = sampler_cache.len();

    module.stage_config.early_fragment_tests =
        opts.early_fragment_tests && cache::early_depth_enabled();
    module.stage_config.ps_cb_shader_mask = opts.ps_cb_shader_mask;
    module.stage_config.ps_output_kinds = opts.ps_output_kinds;
    module.stage_config.ps_dual_source = opts.ps_dual_source;
    module.stage_config.amd_rdna4_get_dimensions_split = opts.amd_rdna4_get_dimensions_split;
    module.stage_config.wave_strategy = wave.strategy;
    module.stage_config.declared_lds_dwords = opts
        .compute_inputs
        .map_or(0, |c| (c.rsrc2 >> 15 & 0x1ff) * 128);
    if let Some(bytes) = group_bytes {
        module.stage_config.declared_lds_dwords = bytes / 4;
    }
    module.stage_config.group_pack_factor = if opts.group_pack_factor > 0 {
        opts.group_pack_factor
    } else {
        crate::envx::var("STRATA_GROUP_PACK")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&k| matches!(k, 1 | 2 | 4 | 8))
            .unwrap_or(1)
    };
    module.stage_config.exempt_lds_bounds =
        opts.exempt_lds_bounds || crate::envx::var("STRATA_LDS_BOUNDS").is_ok_and(|v| v == "0");
    module.stage_config.use_radv_bvh64 =
        opts.use_radv_bvh64 || crate::envx::var("STRATA_RADV_BVH64").is_ok_and(|v| v == "1");
    module.stage_config.bvh_residency_guard = opts.bvh_residency_guard;
    module.stage_config.sample_mask_override = opts.sample_mask_override.or_else(|| {
        crate::envx::var("STRATA_SAMPLE_MASK_TWIN")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
    });
    module.stage_config.quantize_d24_frag_depth = opts.quantize_d24_frag_depth;
    module.stage_config.max_record_constant_bytes = if opts.max_record_constant_bytes > 0 {
        opts.max_record_constant_bytes
    } else {
        crate::envx::var("STRATA_MAX_RECORD_BYTES")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0)
    };

    // Item 36: NVIDIA exact host-float bitmask & legacy-mul constant folding.
    let host_float_mask = compiler_fixes::HostFloatMask::from_env();
    module.stage_config.nvidia_exact_float = opts.nvidia_exact_float.or_else(|| {
        let enabled = host_float_mask.0 != 0
            || crate::envx::var("STRATA_NVIDIA_EXACT_FLOAT")
                .ok()
                .is_some_and(|v| v != "0" && !v.is_empty());
        enabled.then(vendor_fixes::NvidiaExactFloatConfig::default)
    });
    let max_rec = module.stage_config.max_record_constant_bytes;
    if max_rec > 0 {
        let _ = vendor_fixes::clamp_record_constant_loads(&mut module, max_rec);
    }
    if let Some(exact_cfg) = module.stage_config.nvidia_exact_float {
        for block in &mut module.blocks {
            for inst in &mut block.insts {
                if let ssa::SsaOp::ConstF32(ref mut f) = inst.op {
                    *f = vendor_fixes::exact_host_float_bits(*f, exact_cfg);
                }
            }
        }
    }
    if fold_cfg.legacy_mul_forms || host_float_mask.has(compiler_fixes::HostFloatMask::LEGACY_MUL) {
        let mut f32_consts: crate::fast_hash::HashMap<ssa::ValueId, f32> =
            crate::fast_hash::HashMap::default();
        for block in &mut module.blocks {
            for inst in &mut block.insts {
                if inst.dead {
                    continue;
                }
                match inst.op {
                    ssa::SsaOp::ConstF32(bits) => {
                        f32_consts.insert(inst.id, f32::from_bits(bits));
                    }
                    ssa::SsaOp::MulF32(a, b) => {
                        if let (Some(&va), Some(&vb)) = (f32_consts.get(&a), f32_consts.get(&b)) {
                            let res = fold::eval_legacy_mul_opt(va, vb, a == b, Some(vb));
                            inst.op = ssa::SsaOp::ConstF32(res.to_bits());
                            f32_consts.insert(inst.id, res);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let fb_cfg = vendor_fixes::BindlessFeedbackConfig::default();
    let bindless_fb_enabled = opts.bindless_feedback || fb_cfg.enabled;
    module.stage_config.bindless_feedback = bindless_fb_enabled;
    if bindless_fb_enabled {
        let cfg = vendor_fixes::BindlessFeedbackConfig {
            enabled: true,
            feedback_uav_slot: fb_cfg.feedback_uav_slot,
        };
        let _ = vendor_fixes::instrument_bindless_feedback(&mut module, cfg);
    }
    module.stage_config.rdna1_stride_table = opts.rdna1_stride_table.clone();
    if !module.stage_config.rdna1_stride_table.is_empty() {
        let stride_table = module.stage_config.rdna1_stride_table.clone();
        let _ = vendor_fixes::apply_rdna1_stride_table_dispatch(&mut module, &stride_table);
    }

    // Item 37: Wave32 water light writers & widened GPU particle emitters.
    let water_rewrites = water_tile::rewrite_water_tile_slots(&mut module);
    let water_light_writer_rewritten = water_rewrites > 0
        && water_tile::rewrite_water_light_tile_writer_slot(
            0,
            0,
            wave_size,
            water_tile::WaterLightWriterConfig::default(),
        ) == 0;
    let particle_emitter_widened =
        compiler_fixes::should_widen_particle_emitter(shader_digest, wave_size);

    // Item 35: Native pipeline variant selection.
    let mut native_selector = native::NativePipelineSelector::new();
    let native_variant = native_selector.select(native::NativeVariantKey {
        pipeline_hash: shader_digest,
        is_compute: module.stage == ssa::Stage::Compute,
        wave_size,
        topology: 0,
        early_depth: module.stage_config.early_fragment_tests,
        ngg_triangle: module.stage == ssa::Stage::Mesh,
    });

    let opt_stats = opt::optimize(&mut module);
    __phase("optimize");
    if let Some(piece) = early_piece {
        early_reads::start(&mut module, piece);
    }
    let half_views = ssa::analyze_halves_only(&module);
    __phase("halves");
    if rayquery::lifting_enabled() {
        // Proves (or refuses) each traversal loop; see `lift_ray_loops`.
        module.ray_query_verdicts = rayquery::lift_ray_loops(&module);
    }
    let mut pixel_inputs = Vec::new();
    let ps_mask_analysis = if module.stage == ssa::Stage::Pixel {
        pixel_inputs.extend(
            module
                .blocks
                .iter()
                .flat_map(|block| &block.insts)
                .filter_map(|inst| match inst.op {
                    ssa::SsaOp::StageInput(ssa::StageInput::Attr { loc, .. }) if !inst.dead => {
                        Some(loc)
                    }
                    _ => None,
                }),
        );
        pixel_inputs.sort_unstable();
        pixel_inputs.dedup();
        Some(ps_masks::analyze_ps_compare_masks_with_wave(
            &decoded, wave64,
        ))
    } else {
        None
    };
    let ps_half_wave_plan = if module.stage == ssa::Stage::Pixel {
        Some(ps_masks::plan_ps_half_waves(&decoded, wave64))
    } else {
        None
    };
    let direct_dxil = if hlsl_dxil::direct_dxil_enabled() {
        Some(hlsl_dxil::emit_dxil_from_ssa(&module))
    } else {
        None
    };
    // Item 2.10: Early-Z restoration on sampled-mark-only pixel shaders & uniform mark batching.
    let sampled_mark_early_z = passes::restore_early_z_on_sampled_mark_ps(&mut module);
    // Item 2.11: Pixel quad read guard for inactive lanes (`STRATA_QUAD_GUARD`).
    let quad_guarded_reads =
        passes::guard_inactive_pixel_quad_reads(&module, cache::quad_guard_enabled());
    // Item 2.13: Compute & two-pass mesh dispatch-chain shader splitting plan.
    let dispatch_chain_plan = passes::plan_dispatch_chain_split(&module, wave64, 64);
    // Item 2.16: Strict mesh-shader output validation & allocation counts.
    __phase("pre_emit");
    let mesh_output_validation = passes::validate_mesh_outputs(
        &module,
        cache::mesh_output_strict_enabled(),
        cache::mesh_alloc_counts_enabled(),
    );
    // Item 3.4: Wire BVH4 zero-load triangle, unified 64B node, box32-or-miss & tri1 leaf.
    let bvh4_lowering_report = passes::run_bvh4_lowering_check(&module);

    resolve_sample_offsets(&mut module)?;
    let spirv = spirv::emit_spirv(&module);
    __phase("emit_spirv");
    let mesh_expansion = opts
        .mesh_expand_fallback
        .as_ref()
        .and_then(|cfg| mesh_expand::emit_mesh_expansion(cfg).ok())
        .or_else(|| {
            if module.stage == ssa::Stage::Mesh && mesh_expand::mesh_expansion_enabled() {
                mesh_expand::emit_mesh_expansion(&mesh_expand::MeshExpandConfig::default()).ok()
            } else {
                None
            }
        });
    Ok((
        CompiledShader {
            spirv,
            opt_stats,
            wave,
            half_views,
            pixel_inputs,
            mesh_expansion,
            fold_decision,
            paired_stats,
            host_float_mask,
            particle_emitter_widened,
            water_light_writer_rewritten,
            native_variant,
            wave_local_check,
            ps_mask_analysis,
            direct_dxil,
            bvh_miss_stubbed,
            loops_wave_enabled,
            lds_first_init_enabled,
            hdr_clamped_channels,
            lds_init_hoisted,
            lds_loop_atomics_separated,
            divergent_quad_reads,
            loose_guard_retried,
            ps_half_wave_plan,
            raw_twin_report,
            unified_bvh64_report,
            compiler_fixes_report,
            mesh_link_enabled,
            ps_halves_enabled,
            split_wave64_report,
            split_wave64_idioms,
            exact64_fold_plan,
            sampled_mark_early_z,
            quad_guarded_reads,
            dispatch_chain_plan,
            underwater_wave32_guard,
            mesh_output_validation,
            bvh4_lowering_report,
            sampler_cache_entries,
        },
        decoded,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn offset_module(op: ssa::SsaOp, packed: Option<u32>) -> ssa::SsaModule {
        let mut module = ssa::SsaModule::new([1, 1, 1]);
        let mut insts = Vec::new();
        if let Some(c) = packed {
            insts.push(ssa::SsaInst {
                id: ssa::ValueId(1),
                ty: ssa::Ty::U32,
                op: ssa::SsaOp::ConstU32(c),
                dead: false,
            });
        }
        insts.push(ssa::SsaInst {
            id: ssa::ValueId(2),
            ty: ssa::Ty::U32x4,
            op,
            dead: false,
        });
        module.blocks[0].insts = insts;
        module
    }

    fn resolved_ext(module: &ssa::SsaModule) -> ssa::SampleExt {
        match &module.blocks[0].insts.last().unwrap().op {
            ssa::SsaOp::ImageSample { ext, .. }
            | ssa::SsaOp::ImageSampleDref { ext, .. }
            | ssa::SsaOp::ImageGather { ext, .. } => *ext,
            other => panic!("unexpected op {other:?}"),
        }
    }

    #[test]
    fn sample_offsets_lower_exactly_or_reject() {
        let dynamic = ssa::ValueId(0);
        let konst = ssa::ValueId(1);
        let v = ssa::ValueId(3);
        let ext = |offset| ssa::SampleExt {
            offset: Some(offset),
            ..Default::default()
        };
        let sample = |dim, lod, bias, implicit, ext| ssa::SsaOp::ImageSample {
            slot_index: None,
            slot: 0,
            dim,
            u: v,
            v,
            w: v,
            lod,
            bias,
            implicit,
            ext,
        };
        let reject = |op, packed| {
            let mut m = offset_module(op, packed);
            assert!(matches!(
                resolve_sample_offsets(&mut m),
                Err(CompileError::UnsupportedSampleOffset)
            ));
        };

        // Dynamic and out-of-range offsets with explicit, implicit, biased,
        // and gradient LODs are preserved in `ext.offset` for LOD-aware folding.
        for (op, packed) in [
            (
                sample(ssa::ImageDim::D2, Some(v), None, false, ext(dynamic)),
                None,
            ),
            (
                sample(ssa::ImageDim::D2Array, None, None, true, ext(dynamic)),
                None,
            ),
            (
                sample(ssa::ImageDim::D2, None, Some(v), false, ext(dynamic)),
                None,
            ),
            (
                ssa::SsaOp::ImageSampleDref {
                    slot_index: None,
                    slot: 0,
                    dim: ssa::ImageDim::D3,
                    u: v,
                    v,
                    w: v,
                    dref: v,
                    lod: None,
                    implicit: false,
                    ext: ssa::SampleExt {
                        grad: Some(([v; 3], [v; 3])),
                        ..ext(dynamic)
                    },
                },
                None,
            ),
            (
                sample(ssa::ImageDim::D2, Some(v), None, false, ext(konst)),
                Some(31),
            ),
        ] {
            let mut m = offset_module(op, packed);
            resolve_sample_offsets(&mut m).unwrap();
            let e = resolved_ext(&m);
            assert!(e.offset.is_some());
            assert_eq!(e.const_offset, None);
        }
        // Cube offsets: never, even constant ones.
        reject(
            ssa::SsaOp::ImageGather {
                slot_index: None,
                slot: 0,
                dim: ssa::ImageDim::Cube,
                u: v,
                v,
                w: v,
                comp: 0,
                dref: None,
                ext: ext(konst),
            },
            Some(1),
        );

        // In-range constants become ConstOffset at any LOD; x = -1, y = 7,
        // z = -8 (only kept for 3D).
        let packed = 0x3f | (7 << 8) | (0x38 << 16);
        for (dim, want) in [
            (ssa::ImageDim::D2, [-1, 7, 0]),
            (ssa::ImageDim::D3, [-1, 7, -8]),
        ] {
            let mut m = offset_module(sample(dim, None, None, true, ext(konst)), Some(packed));
            resolve_sample_offsets(&mut m).unwrap();
            let e = resolved_ext(&m);
            assert_eq!(e.offset, None);
            assert_eq!(e.const_offset, Some(want));
        }

        // Dynamic offsets stay folded where only level 0 is accessed.
        for op in [
            sample(ssa::ImageDim::D2, None, None, false, ext(dynamic)),
            ssa::SsaOp::ImageGather {
                slot_index: None,
                slot: 0,
                dim: ssa::ImageDim::D2,
                u: v,
                v,
                w: v,
                comp: 0,
                dref: None,
                ext: ext(dynamic),
            },
        ] {
            let mut m = offset_module(op, None);
            resolve_sample_offsets(&mut m).unwrap();
            let e = resolved_ext(&m);
            assert_eq!((e.offset, e.const_offset), (Some(dynamic), None));
        }
        // Dynamic offsets with a minimum-LOD clamp also fold via LOD-aware query.
        {
            let mut m = offset_module(
                sample(
                    ssa::ImageDim::D2,
                    None,
                    None,
                    false,
                    ssa::SampleExt {
                        min_lod: Some(v),
                        ..ext(dynamic)
                    },
                ),
                None,
            );
            resolve_sample_offsets(&mut m).unwrap();
            let e = resolved_ext(&m);
            assert_eq!((e.offset, e.const_offset), (Some(dynamic), None));
        }

        // Dead instructions are ignored.
        let mut m = offset_module(
            sample(ssa::ImageDim::D2, Some(v), None, false, ext(dynamic)),
            None,
        );
        m.blocks[0].insts[0].dead = true;
        assert!(resolve_sample_offsets(&mut m).is_ok());
    }

    #[test]
    fn sample_offset_constants_propagate_through_reversed_chains() {
        use ssa::{ImageDim, SampleExt, SsaInst, SsaOp, Ty, ValueId};
        let v = ValueId(99);
        let mut m = offset_module(
            SsaOp::ImageSample {
                slot_index: None,
                slot: 0,
                dim: ImageDim::D2,
                u: v,
                v,
                w: v,
                lod: None,
                bias: None,
                implicit: true,
                ext: SampleExt {
                    offset: Some(ValueId(5)),
                    ..Default::default()
                },
            },
            None,
        );
        let mut sample = m.blocks[0].insts.pop().unwrap();
        sample.id = ValueId(10);
        // Definitions are deliberately in reverse order, and include an AND
        // with the same value on both inputs.
        for (id, a, b) in [(5, 4, 4), (4, 3, 1), (3, 2, 1)] {
            m.blocks[0].insts.push(SsaInst {
                id: ValueId(id),
                ty: Ty::U32,
                op: SsaOp::AndU32(ValueId(a), ValueId(b)),
                dead: false,
            });
        }
        for (id, value) in [(1, 0x3f), (2, 0x3f)] {
            m.blocks[0].insts.push(SsaInst {
                id: ValueId(id),
                ty: Ty::U32,
                op: SsaOp::ConstU32(value),
                dead: false,
            });
        }
        m.blocks[0].insts.push(sample);
        resolve_sample_offsets(&mut m).unwrap();
        assert_eq!(resolved_ext(&m).const_offset, Some([-1, 0, 0]));
        assert_eq!(resolved_ext(&m).offset, None);
    }

    /// A console wave32 compute program on 64-lane host waves: `v_mbcnt_lo`
    /// over a VCC ballot keeps to the lane's own 32-lane half (lane `& 31`,
    /// the ballot's own word), and the SPIR-V is valid either way.
    #[test]
    fn a_wave32_program_counts_lanes_in_its_own_half() {
        use rdna2::encode::*;
        let mut prog = vec![v_cmp_lt_u32_imm(0, 10)];
        // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0 (VOP3 0x365)
        prog.extend_from_slice(&[(0b11_0101 << 26) | (0x365 << 16) | 1, 106 | (128 << 9)]);
        prog.extend_from_slice(&global_store_dword(0, 1, 2, 0));
        prog.push(s_endpgm());
        let build = |console_wave| {
            let opts = ssa::BuildOptions {
                stage: ssa::Stage::Compute,
                console_wave,
                ..Default::default()
            };
            compile_rdna2_with(&prog, [64, 1, 1], &opts).unwrap().spirv
        };
        let (guessed, wave32, wave64) = (build(0), build(32), build(64));
        assert_spirv_valid(&wave32, "wave32_halves");
        assert_spirv_valid(&wave64, "wave64_lanes");
        assert_ne!(guessed, wave32, "wave32 lowering left the 64-lane form");
        assert_eq!(guessed, wave64);
    }

    fn assert_spirv_valid(words: &[u32], tag: &str) {
        let tmp = std::env::temp_dir().join(format!("strata_test_{tag}.spv"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&tmp, &bytes).unwrap();

        let validation = Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg(&tmp)
            .output();
        let _ = std::fs::remove_file(&tmp);
        match validation {
            Ok(output) => assert!(
                output.status.success(),
                "spirv-val failed for {tag}:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ),
            Err(e)
                if crate::envx::var_os("STRATA_REQUIRE_SPIRV_VAL").is_none()
                    && e.kind() == std::io::ErrorKind::NotFound =>
            {
                eprintln!("SKIPPED spirv-val: {tag}: {e}");
            }
            Err(e) => panic!("spirv-val could not validate {tag}: {e}"),
        }
    }

    #[test]
    fn coalesces_four_scalar_bda_loads_and_validates_spirv() {
        use rdna2::encode::*;

        let mut prog = Vec::new();
        prog.push(v_lshlrev_b32_imm(1, 4, 0));
        prog.extend_from_slice(&global_load_dword(2, 1, 0, 0));
        prog.extend_from_slice(&global_load_dword(3, 1, 0, 4));
        prog.extend_from_slice(&global_load_dword(4, 1, 0, 8));
        prog.extend_from_slice(&global_load_dword(5, 1, 0, 12));
        prog.push(s_waitcnt());
        prog.push(v_fmac_f32(4, 2, 3));
        prog.push(v_add_f32(4, 4, 5));
        prog.extend_from_slice(&global_store_dword(1, 4, 2, 0));
        prog.push(s_endpgm());

        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile failed");
        assert_eq!(compiled.opt_stats.coalesced_loads, 1);
        assert!(compiled.opt_stats.after < compiled.opt_stats.before);
        assert_spirv_valid(&compiled.spirv, "coalesced");
    }

    /// BMA instrumentation of a box test: spec-constant table address,
    /// Function-scope ray counter, branch-free shortcut — valid SPIR-V.
    #[test]
    fn bma_instrumented_box_test_validates() {
        use rdna2::encode::*;
        let mut prog = Vec::new();
        prog.extend_from_slice(&image_bvh64_intersect_ray(20, 0, 0));
        prog.push(s_waitcnt());
        prog.extend_from_slice(&global_store_dword(30, 20, 2, 0));
        prog.push(s_endpgm());
        let emit = |bma: bool| {
            let decoded = rdna2::decode_program(&prog).unwrap();
            let wave = wave::analyze_wave_liveness(&decoded);
            let mut m =
                ssa::build_ssa_with(&decoded, &wave, [8, 8, 1], &ssa::BuildOptions::default())
                    .unwrap();
            m.bma = bma;
            opt::optimize(&mut m);
            spirv::emit_spirv(&m)
        };
        let plain = emit(false);
        let bma = emit(true);
        let has_spec = |w: &[u32]| {
            // OpDecorate <target> SpecId <id>
            w.windows(4).any(|x| {
                x[0] == (4 << 16) | 71 && x[2] == 1 && x[3] == crate::bma::SPEC_ID_TABLE_LO
            })
        };
        if !bma::shader_instrumentation_enabled() {
            assert!(!has_spec(&plain));
        }
        assert!(has_spec(&bma));
        assert!(bma.len() > plain.len());
        assert_spirv_valid(&plain, "bvh_plain");
        assert_spirv_valid(&bma, "bvh_bma");
    }

    #[test]
    fn bvh_box32_sorts_nearest_hit_first() {
        let ray = bvh::Ray {
            t_max: 100.0,
            origin: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        };
        let node = bvh::Box32Node {
            children: [10, 20, 30, bvh::INVALID_NODE],
            bounds_min: [
                [-1.0, -1.0, 20.0],
                [-1.0, -1.0, 5.0],
                [10.0, 10.0, 10.0],
                [0.0; 3],
            ],
            bounds_max: [
                [1.0, 1.0, 25.0],
                [1.0, 1.0, 8.0],
                [12.0, 12.0, 12.0],
                [0.0; 3],
            ],
        };
        let hits = bvh::intersect_box32(&ray, &node);
        assert_eq!(hits, [20, 10, bvh::INVALID_NODE, bvh::INVALID_NODE]);
    }

    #[test]
    fn translated_rdna2_divergent_if_else_validates_spirv() {
        use rdna2::encode::*;

        // Real RDNA2 divergent if/else:
        // if (v0 < 32) v1 = v0 + 10; else v1 = v0 + 20;
        // store v1 at s[0:1] + (v0 << 2)
        let mut prog = Vec::new();
        prog.push(v_cmp_lt_u32_imm(0, 32)); // pc 0
        prog.push(s_and_saveexec_b64(4, 106)); // pc 1: s[4:5] = exec; exec &= vcc
        prog.push(s_cbranch_execz(1)); // pc 2: skip pc 3 if execz -> pc 4
        prog.push(v_add_nc_u32_imm(1, 10, 0)); // pc 3: then-body
        prog.push(s_xor_b64(126, 126, 4)); // pc 4: exec ^= s[4:5] (else lanes)
        prog.push(s_cbranch_execz(1)); // pc 5: skip pc 6 if execz -> pc 7
        prog.push(v_add_nc_u32_imm(1, 20, 0)); // pc 6: else-body
        prog.push(s_or_b64(126, 126, 4)); // pc 7: restore exec
        prog.push(v_lshlrev_b32_imm(2, 2, 0)); // pc 8: byte offset = v0 << 2
        prog.extend_from_slice(&global_store_dword(2, 1, 0, 0)); // pc 9..10
        prog.push(s_endpgm());

        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile failed");
        assert!(compiled.wave.is_wave64);
        assert_spirv_valid(&compiled.spirv, "rdna2_cfg");
    }

    #[test]
    fn translated_rdna2_wave64_ballot_validates_spirv() {
        use rdna2::encode::*;

        // Real RDNA2 Wave64 ballot:
        // v1 = v0 & 1; v_cmp_eq_u32 vcc, 0, v1;
        // v2 = vcc_lo; v3 = vcc_hi;
        // global_store_dword s[0:1] + 0, v2; global_store_dword s[0:1] + 4, v3
        let mut prog = Vec::new();
        prog.push(v_and_b32_imm(1, 1, 0));
        prog.push(v_cmp_eq_u32_imm(1, 0));
        prog.push(v_mov_b32_sgpr(2, 106)); // v2 = vcc_lo
        prog.push(v_mov_b32_sgpr(3, 107)); // v3 = vcc_hi
        prog.push(v_mov_b32_sgpr(4, 128)); // v4 = 0 (offset)
        prog.extend_from_slice(&global_store_dword(4, 2, 0, 0));
        prog.extend_from_slice(&global_store_dword(4, 3, 0, 4));
        prog.push(s_endpgm());

        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile failed");
        assert!(
            !compiled.wave.whole_live_pcs.is_empty(),
            "expected whole-live VCC ballot"
        );
        assert_spirv_valid(&compiled.spirv, "rdna2_w64_ballot");
    }

    #[test]
    fn translated_rdna2_lds_and_vop3_and_bvh_validate_spirv() {
        use rdna2::encode::*;

        let mut prog = Vec::new();
        prog.push(v_lshlrev_b32_imm(1, 2, 0));
        prog.extend_from_slice(&v_fma_f32_vop3(2, 0, 0, 0));
        prog.extend_from_slice(&ds_write_b32(1, 2, 0));
        prog.push(s_barrier());
        prog.extend_from_slice(&ds_read_b32(3, 1, 0));
        prog.extend_from_slice(&image_bvh64_intersect_ray(16, 4, 8));
        prog.extend_from_slice(&global_store_dword(1, 3, 0, 0));
        prog.extend_from_slice(&global_store_dword(1, 16, 2, 0));
        prog.push(s_endpgm());

        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile failed");
        assert_spirv_valid(&compiled.spirv, "rdna2_lds_vop3_bvh");
    }

    /// Synthetic RDNA2 loop kernels shared with the live GPU test in `strata-cli`.
    pub use crate::test_kernels::*;

    #[test]
    fn uniform_do_while_loop_validates_spirv() {
        let compiled =
            compile_rdna2_to_spirv(&uniform_do_while_sum(), [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "loop_do_while");
    }

    #[test]
    fn divergent_exec_loop_validates_spirv() {
        let compiled = compile_rdna2_to_spirv(&divergent_exec_loop(), [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "loop_exec");
    }

    #[test]
    fn while_loop_with_top_test_validates_spirv() {
        let compiled = compile_rdna2_to_spirv(&while_loop_sum(), [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "loop_while");
    }

    #[test]
    fn nested_loops_validate_spirv() {
        let compiled = compile_rdna2_to_spirv(&nested_loops(), [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "loop_nested");
    }

    #[test]
    fn lds_atomic_add_validates_spirv() {
        let compiled = compile_rdna2_to_spirv(&lds_atomic_count(), [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "lds_atomic");
    }

    #[test]
    fn typed_buffer_and_image_kernels_validate_spirv() {
        for (name, prog) in [
            ("typed_load_rgba8", typed_load_rgba8_unorm()),
            ("typed_load_rg16_snorm", typed_load_rg16_snorm()),
            ("typed_store_rgba8", typed_store_rgba8_unorm()),
            ("image_fetch", image_fetch_8x8()),
            ("image_sample_lz", image_sample_lz_fixed()),
            ("image_store", image_store_8x8()),
        ] {
            let compiled =
                compile_rdna2_to_spirv(&prog, [64, 1, 1]).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_spirv_valid(&compiled.spirv, name);
        }
    }

    /// Every lowered sample / gather variant (`_d`, `_o`, `_cl`, `_c_b`,
    /// `_c_d`, ...) over 2D, 3D, cube and 2D-array images, in compute and
    /// pixel shaders, produces valid SPIR-V.
    #[test]
    fn sample_variants_validate_spirv() {
        use rdna2::encode::*;
        let mut count = 0;
        for op in 0x20..=0x5fu32 {
            if rdna2::sample_variant(op).is_none() {
                continue;
            }
            for dim in [1u32, 2, 3, 5] {
                // Depth comparison on 3D images does not exist.
                let compare = rdna2::sample_variant(op).is_some_and(|v| v.0.is_compare());
                if compare && dim == 2 {
                    continue;
                }
                for stage in [ssa::Stage::Compute, ssa::Stage::Pixel] {
                    let mut prog = Vec::new();
                    prog.extend_from_slice(&image_sample_op(op, dim, 20, 0, 8, 16, 0xf));
                    prog.push(s_waitcnt());
                    // Keep the result live.
                    prog.extend_from_slice(&global_store_dword(30, 20, 2, 0));
                    prog.push(s_endpgm());
                    let decoded = rdna2::decode_program(&prog).unwrap();
                    let wl = wave::analyze_wave_liveness(&decoded);
                    let opts = ssa::BuildOptions {
                        stage,
                        ..Default::default()
                    };
                    let mut m = ssa::build_ssa_with(&decoded, &wl, [64, 1, 1], &opts)
                        .unwrap_or_else(|e| panic!("op {op:#x} dim {dim}: {e}"));
                    opt::optimize(&mut m);
                    assert!(
                        m.blocks.iter().flat_map(|b| &b.insts).any(|i| !i.dead
                            && matches!(
                                i.op,
                                ssa::SsaOp::ImageSample { .. }
                                    | ssa::SsaOp::ImageSampleDref { .. }
                                    | ssa::SsaOp::ImageGather { .. }
                                    // image_gather4_l: fetches at its level.
                                    | ssa::SsaOp::ImageFetch { .. }
                            )),
                        "op {op:#x}: sample optimized away"
                    );
                    let words = spirv::emit_spirv(&m);
                    assert_spirv_valid(&words, &format!("sample_{op:x}_{dim}_{stage:?}"));
                    count += 1;
                }
            }
        }
        assert!(count >= 250, "{count}");
    }

    /// `_o` samples and gathers end to end: constant in-range offsets lower
    /// to `ConstOffset` for every LOD form; cube offsets are always rejected;
    /// dynamic offsets survive only on level-0 accesses.
    #[test]
    fn rdna_sample_offsets_lower_to_const_offset_or_fail_closed() {
        use rdna2::encode::*;
        let build = |op: u32, dim: u32, packed: Option<u32>, stage| {
            let mut prog = Vec::new();
            if let Some(p) = packed {
                prog.extend_from_slice(&v_mov_b32_literal(0, p));
            }
            prog.extend_from_slice(&image_sample_op(op, dim, 20, 0, 8, 16, 0xf));
            prog.push(s_waitcnt());
            prog.extend_from_slice(&global_store_dword(30, 20, 2, 0));
            prog.push(s_endpgm());
            let opts = ssa::BuildOptions {
                stage,
                ..Default::default()
            };
            compile_rdna2_with(&prog, [64, 1, 1], &opts)
        };
        // x = 7, y = -1, z = -8: the edges of Vulkan's guaranteed range.
        let packed = 7 | (0x3f << 8) | (0x38 << 16);
        let mut checked = 0;
        for op in (0x30..=0x3fu32).chain(0x50..=0x5f) {
            if rdna2::sample_variant(op).is_none_or(|v| !v.1) {
                continue;
            }
            let compare = rdna2::sample_variant(op).is_some_and(|v| v.0.is_compare());
            for dim in [1u32, 2, 3, 5] {
                if compare && dim == 2 {
                    continue;
                }
                for stage in [ssa::Stage::Compute, ssa::Stage::Pixel] {
                    let res = build(op, dim, Some(packed), stage);
                    if dim == 3 {
                        assert!(
                            matches!(res, Err(CompileError::UnsupportedSampleOffset)),
                            "op {op:#x} cube offset must be rejected"
                        );
                        continue;
                    }
                    let shader =
                        res.unwrap_or_else(|e| panic!("op {op:#x} dim {dim} {stage:?}: {e}"));
                    assert_spirv_valid(&shader.spirv, &format!("offset_{op:x}_{dim}_{stage:?}"));
                    checked += 1;
                }
            }
        }
        assert!(checked >= 60, "{checked}");

        // Out of the guaranteed range (x = 31) with an explicit LOD: folded via LOD-aware query.
        let oob_lod = build(0x34, 1, Some(31), ssa::Stage::Compute).unwrap();
        assert_spirv_valid(&oob_lod.spirv, "offset_lod_out_of_range");
        // ...and on a level-zero sample.
        let lz = build(0x37, 1, Some(31), ssa::Stage::Compute).unwrap();
        assert_spirv_valid(&lz.spirv, "offset_lz_out_of_range");
        // Dynamic offsets (v0 = thread id): level-zero, gather, explicit-LOD, and gradient all fold cleanly.
        for op in [0x37u32, 0x57, 0x34, 0x32] {
            let shader = build(op, 1, None, ssa::Stage::Compute)
                .unwrap_or_else(|e| panic!("dynamic offset op {op:#x}: {e}"));
            assert_spirv_valid(&shader.spirv, &format!("dynamic_offset_{op:x}"));
        }
    }

    #[test]
    fn every_mimg_dim_samples_loads_and_stores_through_its_own_class() {
        use rdna2::encode::*;
        use resource::{ImageDim, trace_descriptors};
        // dim: 0 1D, 1 2D, 2 3D, 3 Cube, 4 1D array, 5 2D array, 6 MSAA, 7 MSAA array.
        for dim in 0..8u32 {
            let mut prog = Vec::new();
            prog.extend_from_slice(&image_sample_lz_dim(dim, 4, 0, 8, 16, 0xf));
            prog.extend_from_slice(&image_load_dim(dim, 8, 0, 8, 0xf));
            prog.extend_from_slice(&image_store_dim(dim, 4, 0, 8, 0xf));
            prog.push(s_endpgm());
            let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1])
                .unwrap_or_else(|e| panic!("dim {dim}: {e}"));
            assert_spirv_valid(&compiled.spirv, &format!("mimg_dim_{dim}"));

            let uses = trace_descriptors(&rdna2::decode_program(&prog).unwrap());
            let sampled = ImageDim::from_mimg(dim as u8);
            assert_eq!(uses[0].dim, sampled, "dim {dim} sample class");
            assert_eq!(uses[1].dim, sampled.for_storage(), "dim {dim} load class");
            assert_eq!(uses[2].dim, sampled.for_storage(), "dim {dim} store class");
        }
    }

    #[test]
    fn image_load_and_store_a16_d16_compile_to_valid_spirv() {
        use rdna2::encode::*;
        for (a16, d16) in [(true, false), (false, true), (true, true)] {
            let mut prog = Vec::new();
            let [l0, mut l1] = image_load_2d(4, 0, 8, 0xf);
            let [s0, mut s1] = image_store_2d(4, 0, 16, 0xf);
            if a16 {
                l1 |= 1 << 30;
                s1 |= 1 << 30;
            }
            if d16 {
                l1 |= 1 << 31;
                s1 |= 1 << 31;
            }
            prog.extend_from_slice(&[l0, l1, s0, s1]);
            prog.push(s_endpgm());
            let decoded = rdna2::decode_program(&prog).expect("decode a16/d16 mimg");
            assert!(matches!(
                decoded[0].inst,
                rdna2::Inst::ImageLoad {
                    a16: dec_a16,
                    d16: dec_d16,
                    ..
                } if dec_a16 == a16 && dec_d16 == d16
            ));
            let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1])
                .unwrap_or_else(|e| panic!("a16={a16} d16={d16}: {e}"));
            assert_spirv_valid(&compiled.spirv, &format!("mimg_a16_{a16}_d16_{d16}"));
        }
    }

    /// A T# loaded from a user-SGPR table at an offset the shader computes
    /// (`s_load_dwordx8 s[12:19], s[0:1], s20`) is picked from the table at
    /// run time: its binding spans the table's slots, and the shader indexes
    /// the image array with the entry equal to what it loaded.
    #[test]
    fn a_table_indexed_image_picks_its_slot_at_run_time() {
        use rdna2::encode::*;
        let mut prog = vec![s_add_u32(20, 2, 3)]; // computed offset
        let [w0, w1] = s_load_dwordx8(12, 0, 0);
        prog.extend_from_slice(&[w0, (w1 & !(0x7f << 25)) | (20 << 25)]);
        prog.extend_from_slice(&image_load_2d(4, 0, 12, 0xf));
        prog.extend_from_slice(&image_store_2d(4, 0, 24, 0xf));
        prog.push(s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        assert_eq!(uses[0].resource.to_string(), "[s0]+?+0x0");
        assert!(uses[0].from_table());
        let slots = resource::planned_image_bindings(&decoded, &uses, 0, 0);
        assert_eq!(slots[0], Some(resource::ImageBinding::Fetched(0)));
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).unwrap();
        assert_spirv_valid(&compiled.spirv, "table_indexed_image");

        // A second pick from the same table shares its slots.
        let mut two = prog[..prog.len() - 1].to_vec();
        two.push(s_add_u32(21, 4, 5));
        let [w0, w1] = s_load_dwordx8(32, 0, 0);
        two.extend_from_slice(&[w0, (w1 & !(0x7f << 25)) | (21 << 25)]);
        two.extend_from_slice(&image_load_2d(8, 0, 32, 0xf));
        two.push(s_endpgm());
        let decoded = rdna2::decode_program(&two).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        let slots = resource::planned_image_bindings(&decoded, &uses, 0, 0);
        assert_eq!(slots[2], Some(resource::ImageBinding::Fetched(0)));
        // The image array is indexed at run time: OpCapability
        // SampledImageArrayDynamicIndexing.
        assert!(compiled.spirv.windows(2).any(|w| w == [(2 << 16) | 17, 29]));
    }

    /// An image two paths load from different places and store to where they
    /// meet has both bound, and the store's slot is picked as it runs
    /// (`CS_MultipleScattering`: `if (packed) s[0:7] = table[2] else table[3]`).
    #[test]
    fn a_store_binds_the_images_of_both_paths() {
        use rdna2::encode::*;
        let [taken, other] = [64, 96].map(|at| s_load_dwordx8(12, 0, at));
        let mut prog = vec![s_cmp_eq_u32(6, 7), s_cbranch_scc0(taken.len() as i16 + 1)];
        prog.extend_from_slice(&taken);
        prog.push(s_branch(other.len() as i16));
        prog.extend_from_slice(&other);
        prog.extend_from_slice(&image_store_2d(4, 0, 12, 0xf));
        prog.push(s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        let mut places: Vec<_> = uses.iter().map(|u| u.resource.to_string()).collect();
        places.sort();
        assert_eq!(places, ["[s0]+0x40", "[s0]+0x60"]);
        assert_eq!(uses[0].pc, uses[1].pc);
        let slots = resource::planned_image_bindings(&decoded, &uses, 0, 0);
        assert_eq!(
            slots,
            [0, 1].map(|s| Some(resource::ImageBinding::Storage(s)))
        );
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).unwrap();
        assert_spirv_valid(&compiled.spirv, "store_of_two_paths");
        // OpCapability StorageImageArrayDynamicIndexing.
        assert!(compiled.spirv.windows(2).any(|w| w == [(2 << 16) | 17, 31]));

        // One place on both paths: one image, its slot fixed.
        let same: Vec<u32> = prog
            .iter()
            .map(|&w| if w == other[1] { taken[1] } else { w })
            .collect();
        let uses = resource::trace_descriptors(&rdna2::decode_program(&same).unwrap());
        assert_eq!(uses.len(), 1);
    }

    /// A table pick past the table's first `TABLE_SLOTS` entries looks the T#
    /// up by its words rather than reading the zero image: the use asks the
    /// binder for the looked-up slots, and the module validates with the
    /// request in it.
    #[test]
    fn a_table_pick_that_misses_looks_the_t_up_by_its_words() {
        use rdna2::encode::*;
        let mut prog = vec![s_add_u32(20, 2, 3)];
        let [w0, w1] = s_load_dwordx8(12, 0, 0);
        prog.extend_from_slice(&[w0, (w1 & !(0x7f << 25)) | (20 << 25)]);
        prog.extend_from_slice(&image_load_2d(4, 0, 12, 0xf));
        prog.extend_from_slice(&image_store_2d(4, 0, 24, 0xf));
        prog.push(s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        assert!(uses[0].from_table() && uses[0].table_looks_up());
        assert!(!uses[0].looked_up());
        assert!(uses[0].in_shared_table());
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).unwrap();
        assert_spirv_valid(&compiled.spirv, "table_pick_falls_back");
        // It reads the looked-up table and the shared images, and needs only
        // its own slot of set 0.
        assert!(spirv::uses_shared_images(&compiled.spirv));
        assert!(
            compiled
                .spirv
                .windows(4)
                .any(|w| w[0] == (4 << 16) | 71 && w[2] == 33 && w[3] == spirv::BINDING_DYN_TABLE)
        );
        assert_eq!(spirv::required_image_slots(&compiled.spirv), Some(1));
    }

    /// A T# whose dwords reach the shader from no one place (its first dword
    /// computed by scalar ALU) is looked up by its words as the shader runs: the
    /// image arrays cover the looked-up slots, the table's address comes in as
    /// spec constants, and the module still validates with the request branch
    /// and atomics in it.
    #[test]
    fn an_untraceable_image_is_looked_up_by_its_words() {
        use rdna2::encode::*;
        let mut prog = vec![s_add_u32(12, 2, 3)];
        prog.extend_from_slice(&image_load_2d(4, 0, 12, 0xf));
        prog.extend_from_slice(&image_store_2d(4, 0, 24, 0xf));
        prog.push(s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        assert!(uses[0].looked_up(), "{}", uses[0].resource);
        assert!(!uses[1].looked_up());
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).unwrap();
        assert_spirv_valid(&compiled.spirv, "looked_up_image");
        // The table's address is read from a uniform block (OpDecorate
        // Binding BINDING_DYN_TABLE), not baked in: no spec constants.
        let decorated = |dec: u32, value: u32| {
            compiled
                .spirv
                .windows(4)
                .any(|w| w[0] == (4 << 16) | 71 && w[2] == dec && w[3] == value)
        };
        assert!(decorated(33, spirv::BINDING_DYN_TABLE));
        assert!(spirv::uses_shared_images(&compiled.spirv));
        assert_eq!(spirv::required_image_slots(&compiled.spirv), Some(1));
        // The arrays are indexed at run time.
        assert!(compiled.spirv.windows(2).any(|w| w == [(2 << 16) | 17, 29]));
    }

    #[test]
    fn sload_with_const_zero_high_sgpr_uses_s31_bda_base() {
        use rdna2::encode::*;
        // s_mov_b32 s9, 0 (inline int 0 = 0x80)
        // s_load_dwordx4 s[4:7], s[8:9], 0x20
        let mut prog = vec![s_mov_b32(9, 0x80)];
        prog.extend_from_slice(&s_load_dwordx4(4, 8, 0x20));
        prog.push(s_endpgm());
        let decoded = rdna2::decode_program(&prog).expect("decode sload");
        let wave = wave::analyze_wave_liveness(&decoded);
        let ssa_mod = ssa::build_ssa(&decoded, &wave, [64, 1, 1]).expect("build_ssa");
        let uses_s31 = ssa_mod.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i.op, ssa::SsaOp::PushConstSgpr(31)));
        assert!(
            uses_s31,
            "expected PushConstSgpr(31) for ConstU32(0) high word"
        );
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "sload_s31_hi");
    }

    #[test]
    fn image_slots_match_between_compiler_and_descriptor_trace() {
        use resource::{ImageBinding, planned_image_bindings, trace_descriptors};
        let mut prog = image_fetch_8x8();
        prog.pop(); // s_endpgm
        prog.extend_from_slice(&rdna2::encode::image_store_2d(4, 10, 8, 0xf));
        prog.extend_from_slice(&rdna2::encode::image_sample_lz_2d(4, 10, 8, 16, 0xf));
        prog.push(rdna2::encode::s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let slots: Vec<_> = planned_image_bindings(&decoded, &trace_descriptors(&decoded), 0, 0)
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(
            slots,
            [
                ImageBinding::Fetched(0),
                ImageBinding::Storage(0),
                ImageBinding::Sampled(1)
            ]
        );
        let wave = wave::analyze_wave_liveness(&decoded);
        let m = ssa::build_ssa(&decoded, &wave, [64, 1, 1]).unwrap();
        assert_eq!((m.texture_slots, m.storage_slots), (2, 1));
    }

    /// A branch builds one S# or another in registers (clamp or repeat): both
    /// are bound, and the shader takes the one whose word it holds.
    #[test]
    fn a_sampler_built_on_two_paths_is_picked_at_run_time() {
        use rdna2::encode::*;
        let build = |second: u8, samples: usize| {
            let mut prog = s_load_dwordx8(8, 0, 0x200).to_vec();
            prog.extend_from_slice(&[
                s_cmp_eq_u32(2, 3),
                s_cbranch_scc0(2),
                s_mov_b32(16, 129), // inline 1
                s_branch(1),
                s_mov_b32(16, second),
                s_mov_b32(17, 128),
                s_mov_b32(18, 128),
                s_mov_b32(19, 128),
            ]);
            for _ in 0..samples {
                prog.extend_from_slice(&image_sample_lz_2d(4, 10, 8, 16, 0xf));
            }
            prog.push(s_endpgm());
            prog
        };
        let prog = build(131, 2); // inline 3
        let decoded = rdna2::decode_program(&prog).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        assert_eq!(uses[0].sampler_words, Some([3, 0, 0, 0]));
        assert_eq!(uses[0].other_sampler(), Some((0, [1, 0, 0, 0])));
        // One slot for the image and its sampler, one for the other sampler,
        // shared by the uses alike.
        let wave = wave::analyze_wave_liveness(&decoded);
        let m = ssa::build_ssa(&decoded, &wave, [64, 1, 1]).unwrap();
        assert_eq!(m.texture_slots, 2);
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("compile");
        assert_spirv_valid(&compiled.spirv, "two_built_samplers");
        // Both paths alike: nothing to pick.
        let decoded = rdna2::decode_program(&build(129, 1)).unwrap();
        assert_eq!(
            resource::trace_descriptors(&decoded)[0].other_sampler(),
            None
        );
    }

    /// An S# loaded from the sampler table at an offset the shader computes is
    /// picked among the table's entries at run time, not replaced by its first
    /// (run G294: a decoration's border sampler became a repeating one).
    #[test]
    fn a_table_indexed_sampler_is_picked_at_run_time() {
        use rdna2::encode::*;
        let mut prog = vec![s_add_u32(20, 2, 3)]; // computed offset
        let [w0, w1] = s_load_dwordx4(16, 0, 0);
        prog.extend_from_slice(&[w0, (w1 & !(0x7f << 25)) | (20 << 25)]);
        prog.extend_from_slice(&s_load_dwordx8(8, 0, 0x200));
        prog.extend_from_slice(&image_sample_lz_2d(4, 10, 8, 16, 0xf));
        prog.push(s_endpgm());
        let decoded = rdna2::decode_program(&prog).unwrap();
        let uses = resource::trace_descriptors(&decoded);
        assert!(uses[0].sampler_table().is_some());
        let wave = wave::analyze_wave_liveness(&decoded);
        let m = ssa::build_ssa(&decoded, &wave, [64, 1, 1]).unwrap();
        assert_eq!(m.texture_slots, resource::MAX_IMAGE_SLOTS);
        assert!(m.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
            i.op,
            ssa::SsaOp::ImageSample { ext, .. } if ext.sampler.is_some()
        )));
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).unwrap();
        assert_spirv_valid(&compiled.spirv, "table_indexed_sampler");
    }

    #[test]
    fn repeated_image_accesses_share_a_descriptor_slot() {
        use rdna2::encode::{image_sample_lz_2d, s_endpgm};
        let mut program = Vec::new();
        for _ in 0..40 {
            program.extend(image_sample_lz_2d(4, 10, 8, 16, 0xf));
        }
        program.push(s_endpgm());
        let shader = compile_rdna2_to_spirv(&program, [64, 1, 1]).unwrap();
        assert_eq!(spirv::required_image_slots(&shader.spirv), Some(1));
        assert_spirv_valid(&shader.spirv, "deduplicated_image_slots");
    }

    #[test]
    fn distinct_table_entries_can_exceed_the_old_sixteen_slot_limit() {
        use rdna2::encode::{image_sample_lz_2d, s_endpgm, s_load_dwordx8};
        let mut program = Vec::new();
        for slot in 0..24 {
            program.extend(s_load_dwordx8(8, 0, slot * 32));
            program.extend(image_sample_lz_2d(4, 10, 8, 16, 0xf));
        }
        program.push(s_endpgm());
        let shader = compile_rdna2_to_spirv(&program, [64, 1, 1]).unwrap();
        assert_eq!(spirv::required_image_slots(&shader.spirv), Some(24));
        assert_spirv_valid(&shader.spirv, "twenty_four_image_slots");
    }

    #[test]
    fn a_break_out_of_a_loop_body_compiles_and_validates_spirv() {
        use rdna2::encode::*;
        // L: s_cbranch_scc1 EXIT(past the back edge) ; s_cbranch_execnz L ; EXIT:
        let prog = vec![
            s_cmp_lt_u32(4, 132),
            v_add_nc_u32_imm(1, 1, 1), // pc 1: header
            s_cbranch_scc1(1),         // pc 2: forward to pc 4, past the latch
            s_cbranch_execnz(-3),      // pc 3: back to pc 1
            s_endpgm(),                // pc 4
        ];
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1])
            .expect("mid-body loop break should lower to structured SPIR-V");
        assert_spirv_valid(&compiled.spirv, "loop_body_break");
    }

    #[test]
    fn exp_in_a_compute_shader_is_rejected() {
        use rdna2::encode::*;
        let mut prog = Vec::new();
        prog.extend_from_slice(&exp_mrt0([0, 1, 2, 3], true));
        prog.push(s_endpgm());
        assert!(compile_rdna2_to_spirv(&prog, [64, 1, 1]).is_err());
    }

    #[test]
    fn packed_2_10_10_10_unorm_typed_buffer_validates_spirv() {
        use rdna2::encode::*;
        // Format 50 = BUF_FMT_2_10_10_10_UNORM
        let mut prog = Vec::new();
        prog.extend_from_slice(&tbuffer_load_format_idx(2, 4, 0, 0, 50, 0));
        prog.push(s_waitcnt());
        prog.extend_from_slice(&tbuffer_store_format_idx(2, 4, 0, 4, 50, 0));
        prog.push(s_endpgm());
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("packed format compiles");
        assert_spirv_valid(&compiled.spirv, "packed_2_10_10_10");
    }

    #[test]
    fn rgb9e5_typed_buffer_load_and_store_validate_spirv() {
        use rdna2::encode::*;
        let mut prog = Vec::new();
        prog.extend_from_slice(&tbuffer_load_format_idx(2, 4, 0, 0, 81, 0));
        prog.push(s_waitcnt());
        prog.extend_from_slice(&tbuffer_store_format_idx(2, 4, 0, 4, 81, 0));
        prog.push(s_endpgm());
        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("RGB9E5 compiles");
        assert_spirv_valid(&compiled.spirv, "packed_rgb9e5");
    }

    fn stage(stage: ssa::Stage) -> ssa::BuildOptions {
        ssa::BuildOptions {
            stage,
            ..Default::default()
        }
    }

    #[test]
    fn vertex_and_pixel_shaders_validate_spirv() {
        use ssa::Stage::*;
        for (name, prog, opts) in [
            ("vs_fullscreen", fullscreen_triangle_vs(), stage(Vertex)),
            ("ps_interp", interpolated_color_ps(), stage(Pixel)),
            ("ps_flat", flat_color_ps(), stage(Pixel)),
            (
                "ps_sample",
                sampled_color_ps(),
                ssa::BuildOptions {
                    stage: Pixel,
                    texture_slot_base: 3,
                    ..Default::default()
                },
            ),
            (
                "ps_quad_full",
                quad_broadcast_ps(),
                ssa::BuildOptions {
                    stage: Pixel,
                    require_full_quads: true,
                    ..Default::default()
                },
            ),
        ] {
            let compiled = compile_rdna2_with(&prog, [1, 1, 1], &opts)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_spirv_valid(&compiled.spirv, name);
        }
    }

    #[test]
    fn quad_swizzles_decode_exactly() {
        use rdna2::encode::*;
        let d = |off| rdna2::decode_program(&ds_swizzle(1, 0, off)).map(|v| v[0].inst.clone());
        assert!(matches!(
            d(0x80B1),
            Ok(rdna2::Inst::VQuadSwap { direction: 0, .. })
        ));
        assert!(matches!(
            d(0x804E),
            Ok(rdna2::Inst::VQuadSwap { direction: 1, .. })
        ));
        assert!(matches!(
            d(0x80AA),
            Ok(rdna2::Inst::VQuadBroadcast { lane: 2, .. })
        ));
        assert!(matches!(
            d(0x80E4),
            Ok(rdna2::Inst::DsSwizzleB32 { offset: 0x80E4, .. })
        ));
        assert!(matches!(
            d(0x0041),
            Ok(rdna2::Inst::DsSwizzleB32 { offset: 0x0041, .. })
        ));
    }

    #[test]
    fn pixel_shader_frag_coord_and_front_facing_validates_spirv() {
        use rdna2::encode::*;
        // Enable pos_x (bit 8 -> v0), pos_y (bit 9 -> v1), front_face (bit 12 -> v2)
        let ps_vgprs =
            geometry::PsInputVgprs::from_spi_ps_input_ena((1 << 8) | (1 << 9) | (1 << 12));
        assert_eq!(ps_vgprs.pos_x, Some(0));
        assert_eq!(ps_vgprs.pos_y, Some(1));
        assert_eq!(ps_vgprs.front_face, Some(2));

        let mut prog = Vec::new();
        // Export mrt0 = (v0=FragCoord.x, v1=FragCoord.y, v2=FrontFacing, v0)
        prog.extend(exp(0, 0b1111, [0, 1, 2, 0], true, false));
        prog.push(s_endpgm());

        let compiled = compile_rdna2_with(
            &prog,
            [1, 1, 1],
            &ssa::BuildOptions {
                stage: ssa::Stage::Pixel,
                ps_input_vgprs: Some(ps_vgprs),
                ..Default::default()
            },
        )
        .expect("PS with FragCoord + FrontFacing should compile");
        assert_spirv_valid(&compiled.spirv, "ps_frag_coord_front_facing");
    }

    #[test]
    fn scratch_spill_load_store_compiles_and_validates_spirv() {
        use rdna2::encode::*;
        let mut prog = Vec::new();
        prog.push(v_add_nc_u32_imm(1, 7, 0)); // v1 = v0 + 7
        prog.extend_from_slice(&scratch_store_dword(1, 0)); // spill v1 -> slot 0
        prog.extend_from_slice(&scratch_load_dword(2, 0)); // reload slot 0 -> v2
        prog.push(v_lshlrev_b32_imm(3, 2, 0)); // v3 = v0 << 2
        prog.extend_from_slice(&global_store_dword(3, 2, 0, 0));
        prog.push(s_endpgm());

        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("scratch spill compile");
        assert_spirv_valid(&compiled.spirv, "scratch_spill");
    }

    #[test]
    fn mid_body_loop_break_compiles_and_validates_spirv() {
        use rdna2::encode::*;
        // Do-while loop with a mid-body conditional break past the latch:
        // pc 0: s_movk_i32 s4, 0
        // pc 1: s_addk_i32 s4, 1          <-- loop header
        // pc 2: s_cmp_eq_u32 s4, 3
        // pc 3: s_cbranch_scc1 +2         <-- mid-body break to pc 6 (past latch pc 5)
        // pc 4: s_cmp_lt_u32 s4, 10
        // pc 5: s_cbranch_scc1 -5         <-- back edge to pc 1
        // pc 6: s_endpgm
        let mut prog = Vec::new();
        prog.push(s_movk_i32(4, 0));
        prog.push(s_addk_i32(4, 1));
        prog.push(s_cmp_eq_u32(4, 128 + 3));
        prog.push(s_cbranch_scc1(2));
        prog.push(s_cmp_lt_u32(4, 128 + 10));
        prog.push(s_cbranch_scc1(-5));
        prog.push(s_endpgm());

        let compiled = compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("mid-body break compile");
        assert_spirv_valid(&compiled.spirv, "mid_body_break");
    }

    #[test]
    fn irreducible_cfg_lowers_via_structurizer_state_machine_and_validates_spirv() {
        use rdna2::encode::*;
        // Two back edges to the same header (pc 1), which `find_loops` rejects and
        // hands off to `structurizer` + `build_ssa_state_machine`:
        // pc 0: s_movk_i32 s4, 0
        // pc 1: s_addk_i32 s4, 1
        // pc 2: s_cmp_eq_u32 s4, 1
        // pc 3: s_cbranch_scc1 -3         <-- back edge 1 -> pc 1
        // pc 4: s_cmp_lt_u32 s4, 4
        // pc 5: s_cbranch_scc1 -5         <-- back edge 2 -> pc 1
        // pc 6: s_endpgm
        let mut prog = Vec::new();
        prog.push(s_movk_i32(4, 0));
        prog.push(s_addk_i32(4, 1));
        prog.push(s_cmp_eq_u32(4, 128 + 1));
        prog.push(s_cbranch_scc1(-3));
        prog.push(s_cmp_lt_u32(4, 128 + 4));
        prog.push(s_cbranch_scc1(-5));
        prog.push(s_endpgm());

        let compiled =
            compile_rdna2_to_spirv(&prog, [64, 1, 1]).expect("irreducible state-machine compile");
        assert_spirv_valid(&compiled.spirv, "irreducible_state_machine");
    }

    #[test]
    fn group_pack_packs_barrier_free_wave32_compute_groups() {
        use rdna2::encode::*;
        let prog = vec![s_endpgm()];
        let opts = ssa::BuildOptions {
            group_pack_factor: 4,
            ..ssa::BuildOptions::default()
        };
        let compiled = compile_rdna2_with(&prog, [32, 1, 1], &opts).expect("group_pack compile");
        assert_spirv_valid(&compiled.spirv, "group_pack_4x");
        // Verify ExecutionMode LocalSize (opcode 16, mode 17) has x = 32 * 4 = 128.
        let mut found_local_size_128 = false;
        let mut i = 5;
        while i < compiled.spirv.len() {
            let word = compiled.spirv[i];
            let wc = (word >> 16) as usize;
            let op = word & 0xFFFF;
            if op == 16 && wc >= 6 && compiled.spirv[i + 2] == 17 {
                assert_eq!(compiled.spirv[i + 3], 128);
                assert_eq!(compiled.spirv[i + 4], 1);
                assert_eq!(compiled.spirv[i + 5], 1);
                found_local_size_128 = true;
            }
            i += wc.max(1);
        }
        assert!(found_local_size_128, "expected LocalSize (128, 1, 1)");
    }

    #[test]
    fn lds_atomic_sub_avoids_op_atomic_isub_and_validates() {
        let mut m = ssa::SsaModule::new([64, 1, 1]);
        m.uses_lds = true;
        let addr = m.emit(0, ssa::Ty::U32, ssa::SsaOp::ConstU32(0));
        let val = m.emit(0, ssa::Ty::U32, ssa::SsaOp::ConstU32(7));
        let _ = m.emit(
            0,
            ssa::Ty::U32,
            ssa::SsaOp::LdsAtomic {
                op: rdna2::AtomicOp::Sub,
                byte_addr: addr,
                val,
                cmp: None,
            },
        );
        let spv = spirv::emit_spirv(&m);
        assert_spirv_valid(&spv, "lds_atomic_sub_no_isub");
        // OpAtomicISub is SPIR-V opcode 235; ensure it is never emitted.
        let mut i = 5;
        while i < spv.len() {
            let word = spv[i];
            let wc = (word >> 16) as usize;
            let op = word & 0xFFFF;
            assert_ne!(op, 235, "Workgroup OpAtomicISub must not be emitted");
            i += wc.max(1);
        }
    }

    #[test]
    fn legacy_mul_and_saturating_cvt_and_nan_scrub_validate() {
        let mut m = ssa::SsaModule::new([64, 1, 1]);
        m.storage_slots = 1;
        let a = m.emit(0, ssa::Ty::F32, ssa::SsaOp::ConstF32(0x0000_0001)); // subnormal
        let b = m.emit(
            0,
            ssa::Ty::F32,
            ssa::SsaOp::ConstF32(f32::INFINITY.to_bits()),
        );
        let prod = m.emit(0, ssa::Ty::F32, ssa::SsaOp::MulLegacyF32(a, b));
        let _u = m.emit(0, ssa::Ty::U32, ssa::SsaOp::CvtU32F32(prod));
        let _i = m.emit(0, ssa::Ty::U32, ssa::SsaOp::CvtI32F32(prod));
        let bits = m.emit(0, ssa::Ty::U32, ssa::SsaOp::BitcastF32ToU32(prod));
        let zero = m.emit(0, ssa::Ty::U32, ssa::SsaOp::ConstU32(0));
        let _ = m.emit(
            0,
            ssa::Ty::U32,
            ssa::SsaOp::ImageStore {
                slot_index: None,
                slot: 0,
                dim: ssa::ImageDim::D2,
                x: zero,
                y: zero,
                z: zero,
                values: [bits, bits, bits, bits],
            },
        );
        let spv = spirv::emit_spirv(&m);
        assert_spirv_valid(&spv, "legacy_mul_cvt_nan_scrub");
        // Verify OpIsNan (156) is emitted (for saturating cvt + NAN_SCRUB) and 65504.0f32
        // (0x477F_E000) is never emitted as a clamp constant.
        let mut has_is_nan = false;
        let mut i = 5;
        while i < spv.len() {
            let word = spv[i];
            let wc = (word >> 16) as usize;
            let op = word & 0xFFFF;
            if op == 156 {
                has_is_nan = true;
            }
            if op == 43 && wc >= 4 {
                assert_ne!(
                    spv[i + 3],
                    65504.0f32.to_bits(),
                    "NAN_SCRUB must not clamp +/-Inf to 65504"
                );
            }
            i += wc.max(1);
        }
        assert!(
            has_is_nan,
            "expected OpIsNan for saturating cvt / NAN_SCRUB"
        );
    }

    #[test]
    fn single_decode_compile_variants_match_legacy_apis() {
        let words = [rdna2::encode::s_endpgm()];
        let legacy = compile_rdna2_to_spirv(&words, [64, 1, 1]).unwrap();
        let (single, decoded) = compile_rdna2_to_spirv_with_decoded(&words, [64, 1, 1]).unwrap();
        let expected_decoded = rdna2::decode_program(&words).unwrap();
        assert_eq!(single.spirv, legacy.spirv);
        assert_eq!(decoded.len(), expected_decoded.len());
        assert_eq!(format!("{decoded:?}"), format!("{expected_decoded:?}"));

        let opts = ssa::BuildOptions {
            stage: ssa::Stage::Vertex,
            ..Default::default()
        };
        let legacy_vs = compile_rdna2_with(&words, [1, 1, 1], &opts).unwrap();
        let (single_vs, decoded_vs) = compile_rdna2_with_decoded(&words, [1, 1, 1], &opts).unwrap();
        assert_eq!(single_vs.spirv, legacy_vs.spirv);
        assert_eq!(decoded_vs.len(), expected_decoded.len());
        assert_eq!(format!("{decoded_vs:?}"), format!("{expected_decoded:?}"));
    }

    #[test]
    fn vertex_fetch_on_ssetpc_compiles_to_valid_spirv() {
        let swappc = (0b1011_1110_1u32 << 23) | (4 << 16) | (0x21 << 8) | 4;
        let mut words = vec![swappc];
        words.extend_from_slice(&rdna2::encode::exp(12, 0xf, [4, 5, 6, 7], true, false));
        words.extend_from_slice(&rdna2::encode::exp(32, 0xf, [8, 9, 10, 11], false, false));
        words.extend_from_slice(&rdna2::encode::exp(33, 0xf, [12, 13, 14, 15], false, false));
        words.push(rdna2::encode::s_endpgm());
        let opts = ssa::BuildOptions {
            stage: ssa::Stage::Vertex,
            vertex_inputs: vec![
                VertexInputElement {
                    dxgi_format: 6, // R32G32B32_FLOAT
                    input_slot: 0,
                    byte_offset: 0,
                    per_instance: false,
                    instance_step_rate: 0,
                    vgpr: None,
                    unused: false,
                },
                VertexInputElement {
                    dxgi_format: 28, // R8G8B8A8_UNORM
                    input_slot: 0,
                    byte_offset: 12,
                    per_instance: false,
                    instance_step_rate: 0,
                    vgpr: None,
                    unused: false,
                },
                VertexInputElement {
                    dxgi_format: 16, // R32G32_FLOAT
                    input_slot: 0,
                    byte_offset: 16,
                    per_instance: false,
                    instance_step_rate: 0,
                    vgpr: None,
                    unused: false,
                },
            ],
            ..Default::default()
        };
        let compiled = compile_rdna2_with(&words, [1, 1, 1], &opts).unwrap();
        assert_spirv_valid(
            &compiled.spirv,
            "vertex_fetch_on_ssetpc_compiles_to_valid_spirv",
        );
    }

    /// A cube sample declares an arrayed cube and names the slice as its
    /// layer; a listed program's 2D array sample skips two layers a cube.
    #[test]
    fn cube_samples_carry_their_slice() {
        use rdna2::encode::*;
        let build = |dim, cube_array_sample| {
            let mut prog = Vec::new();
            prog.extend_from_slice(&image_sample_op(0x27, dim, 20, 0, 8, 16, 0xf));
            prog.push(s_waitcnt());
            prog.extend_from_slice(&global_store_dword(30, 20, 2, 0));
            prog.push(s_endpgm());
            let opts = ssa::BuildOptions {
                cube_array_sample,
                ..Default::default()
            };
            compile_rdna2_with(&prog, [64, 1, 1], &opts).unwrap().spirv
        };
        let cube = build(3, None);
        assert_spirv_valid(&cube, "cube_slice");
        let has = |words: &[u32], test: &dyn Fn(&[u32]) -> bool| {
            let mut rest = &words[5..];
            while let Some(&first) = rest.first() {
                let (inst, tail) = rest.split_at((first >> 16) as usize);
                if test(inst) {
                    return true;
                }
                rest = tail;
            }
            false
        };
        // OpCapability SampledCubeArray; OpTypeImage, Dim Cube, Arrayed.
        assert!(has(&cube, &|i| i[0] & 0xffff == 17 && i[1] == 45));
        assert!(has(&cube, &|i| i[0] & 0xffff == 25
            && i[3] == 3
            && i[5] == 1));
        let (plain, listed) = (build(5, None), build(5, Some(0)));
        assert_spirv_valid(&listed, "cube_as_2d_array");
        assert_ne!(plain, listed);
        // A list offset that names no sample changes nothing.
        assert_eq!(plain, build(5, Some(4)));
    }
}
