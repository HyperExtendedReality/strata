//! Thin Command-List Recorder, Bind Deduplication & Frame Replay.
//!
//! Combines high-impact optimizations from Strata-Belobug-AMD and Strata-7900XTX:
//! - `STRATA_THIN`: title threads record lightweight commands with zero Vulkan calls;
//!   worker threads translate them in parallel.
//! - `STRATA_BIND_CACHE`: skips redundant render-target & pipeline rebinds.
//! - Integer render-target blend sanitization (console ignores blend on integer RTs,
//!   Vulkan/D3D12 reject the pipeline).
//! - Dispatch recording preserves the original group counts for replay validation.
//! - Compute-written texture readback scheduling (fixes water/boat CPU physics).

/// The smallest `maxComputeWorkGroupCount` Vulkan guarantees per dimension.
pub const MAX_INDIRECT_DISPATCH_GROUPS: u32 = 65_535;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PipelineKey(pub u64);

/// A surface in title memory. Linear: element rows `row_pitch` apart, slices
/// `slice_pitch` apart (elements are texels, or 4×4 blocks). With `tiling`,
/// one level and slice of a texture in the console's layout, `va` the
/// texture's start; the pitches say nothing then.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Surface {
    pub va: u64,
    pub row_pitch: u64,
    pub slice_pitch: u64,
    /// Bytes per element.
    pub bpe: u32,
    #[serde(default)]
    pub tiling: Option<Tiling>,
}

/// A texture in the console's layout (`strata_formats::texture::SurfaceLayout`,
/// as its views are read), and which level and slice of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Tiling {
    /// The swizzle mode.
    pub mode: u8,
    pub three_d: bool,
    pub width: u32,
    pub height: u32,
    /// Slices, or the depth.
    pub depth: u32,
    pub mips: u32,
    /// Texels a block is wide.
    pub block: u32,
    pub level: u32,
    pub slice: u32,
}

impl Tiling {
    pub fn layout(&self, bpe: u32) -> Option<strata_formats::texture::SurfaceLayout> {
        use strata_formats::texture::{Dimension, SurfaceDesc, SurfaceLayout, Swizzle};
        SurfaceLayout::compute(&SurfaceDesc {
            dimension: if self.three_d {
                Dimension::Tex3d
            } else {
                Dimension::Tex2d
            },
            width: self.width,
            height: self.height,
            depth: self.depth,
            mips: self.mips,
            element_bytes: bpe,
            block_dim: self.block,
            samples: 1,
            swizzle: Swizzle(u32::from(self.mode)),
        })
        .ok()
    }
}

impl Surface {
    /// Where the element at `(x, y, z)` is, by a function (the layout is
    /// worked out once).
    pub fn locator(&self) -> Option<impl Fn(u32, u32, u32) -> Option<u64> + use<>> {
        let s = *self;
        let tiled = match s.tiling {
            Some(t) => Some((t, t.layout(s.bpe)?)),
            None => None,
        };
        Some(move |x: u32, y: u32, z: u32| {
            let off = match &tiled {
                Some((t, l)) => l.element_offset(t.level, t.slice, x, y, z)?,
                None => u64::from(z)
                    .checked_mul(s.slice_pitch)?
                    .checked_add(u64::from(y).checked_mul(s.row_pitch)?)?
                    .checked_add(u64::from(x) * u64::from(s.bpe))?,
            };
            s.va.checked_add(off)
        })
    }
}

impl TextureCopy {
    /// The copy as runs of bytes: destination, source, length.
    pub fn runs(&self) -> Option<Vec<(u64, u64, u64)>> {
        let (dst, src) = (self.dst.locator()?, self.src.locator()?);
        let size = u64::from(self.dst.bpe.min(self.src.bpe));
        let mut runs: Vec<(u64, u64, u64)> = Vec::new();
        let at = |o: [u32; 3], x: u32, y: u32, z: u32| {
            Some((
                o[0].checked_add(x)?,
                o[1].checked_add(y)?,
                o[2].checked_add(z)?,
            ))
        };
        for z in 0..self.extent[2] {
            for y in 0..self.extent[1] {
                for x in 0..self.extent[0] {
                    let (a, b, c) = at(self.dst_origin, x, y, z)?;
                    let d = dst(a, b, c)?;
                    let (a, b, c) = at(self.src_origin, x, y, z)?;
                    let s = src(a, b, c)?;
                    match runs.last_mut() {
                        Some(r) if (r.0 + r.2, r.1 + r.2) == (d, s) => r.2 += size,
                        _ => runs.push((d, s, size)),
                    }
                }
            }
        }
        Some(runs)
    }
}

/// `CopyTextureRegion`: `extent` elements from `src` at `src_origin` to
/// `dst` at `dst_origin` (x, y in elements, z in slices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TextureCopy {
    pub dst: Surface,
    pub dst_origin: [u32; 3],
    pub src: Surface,
    pub src_origin: [u32; 3],
    pub extent: [u32; 3],
}

/// One argument of an `ExecuteIndirect` command signature, in the order
/// the argument buffer holds them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum IndirectArg {
    /// `D3D12_DRAW_ARGUMENTS` (4 dwords).
    Draw,
    /// `D3D12_DRAW_INDEXED_ARGUMENTS` (5 dwords).
    DrawIndexed,
    /// `D3D12_DISPATCH_ARGUMENTS` (3 dwords).
    Dispatch,
    /// `D3D12_DISPATCH_MESH_ARGUMENTS` (3 dwords).
    DispatchMesh,
    /// `D3D12_DISPATCH_RAYS_DESC` (104 bytes = 26 dwords).
    DispatchRays,
    /// A `D3D12_VERTEX_BUFFER_VIEW` (4 dwords) for `slot`.
    VertexBuffer { slot: u32 },
    /// A `D3D12_INDEX_BUFFER_VIEW` (4 dwords).
    IndexBuffer,
    /// `count` root constants to user SGPR `sgpr` onward.
    Constants { sgpr: u16, count: u16 },
    /// A root CBV/SRV/UAV address (2 dwords) to user SGPRs `sgpr..sgpr+2`.
    RootAddress { sgpr: u16 },
}

impl IndirectArg {
    /// Bytes the argument occupies in the argument buffer.
    pub fn bytes(self) -> u32 {
        match self {
            IndirectArg::Draw => 16,
            IndirectArg::DrawIndexed => 20,
            IndirectArg::Dispatch | IndirectArg::DispatchMesh => 12,
            IndirectArg::DispatchRays => 104,
            IndirectArg::VertexBuffer { .. } | IndirectArg::IndexBuffer => 16,
            IndirectArg::Constants { count, .. } => 4 * u32::from(count),
            IndirectArg::RootAddress { .. } => 8,
        }
    }
}

/// An `ExecuteIndirect` command signature.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct IndirectLayout {
    pub stride: u32,
    pub args: Vec<IndirectArg>,
}

/// One bottom-level geometry of a `BuildRaytracingAccelerationStructure`,
/// read from title memory when the build executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AccelGeometry {
    Triangles {
        /// 3x4 row-major float transform address (0: identity).
        transform: u64,
        /// `DXGI_FORMAT` of indices (0: none, 42 `R32_UINT`, 57 `R16_UINT`).
        index_format: u32,
        /// `DXGI_FORMAT` of positions (6 `R32G32B32_FLOAT`, 16 `R32G32_FLOAT`,
        /// 10 `R16G16B16A16_FLOAT`, 34 `R16G16_FLOAT`).
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_va: u64,
        vertex_va: u64,
        vertex_stride: u64,
        opaque: bool,
    },
    Aabbs {
        count: u64,
        va: u64,
        stride: u64,
        opaque: bool,
    },
}

/// `BuildRaytracingAccelerationStructure`: what to build, and where.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AccelBuild {
    pub dest: u64,
    pub dest_size: u64,
    pub top_level: bool,
    /// Bottom level: the geometries.
    pub geometries: Vec<AccelGeometry>,
    /// Top level: `D3D12_RAYTRACING_INSTANCE_DESC` array address and count.
    pub instances: (u64, u32),
    /// Optional source acceleration structure VA for `PERFORM_UPDATE` refits (0 = in-place `dest`).
    #[serde(default)]
    pub source: u64,
    /// Sanitized `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
    #[serde(default)]
    pub flags: u32,
}

/// Which depth/stencil aspects a clear writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct ClearAspects {
    pub color: bool,
    pub depth: bool,
    pub stencil: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RenderTargetDesc {
    pub console_va: u64,
    pub format_is_integer: bool,
    pub blend_enabled: bool,
}

impl RenderTargetDesc {
    /// Sanitize console RT state for Vulkan/D3D12 (Belobug PR #45 fix).
    pub fn sanitized(mut self) -> Self {
        if self.format_is_integer {
            self.blend_enabled = false;
        }
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ThinCommand {
    BindPipeline(PipelineKey),
    SetRenderTargets(Vec<RenderTargetDesc>),
    PushUserSgprs {
        offset_dw: u8,
        values: Vec<u32>,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
        is_thread_count: bool,
    },
    /// Group counts read at execution from three dwords at `args_va` (a
    /// console address the GPU may have written), then split like `Dispatch`.
    DispatchIndirect {
        args_va: u64,
    },
    DrawInstanced {
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    DrawIndexedInstanced {
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    DrawIndirect {
        args_bda: u64,
        max_verts: u32,
        max_inst: u32,
    },
    ResourceBarrier {
        resource_va: u64,
        state_before: u32,
        state_after: u32,
    },
    CopyBufferRegion {
        dst_va: u64,
        dst_offset: u64,
        src_va: u64,
        src_offset: u64,
        num_bytes: u64,
    },
    /// `UpdateTileMappings`: binds or unbinds 64 KiB sparse tiles for a reserved resource.
    UpdateTileMappings {
        resource_va: u64,
        start_tile: u32,
        tile_count: u32,
        heap_va: u64,
        heap_start_tile: u32,
        unbind: bool,
    },
    /// `CopyTileMappings`: copies sparse tile bindings between two reserved resources.
    CopyTileMappings {
        dst_va: u64,
        src_va: u64,
        tile_count: u32,
    },
    /// Schedule GPU -> CPU readback of a compute-written texture (e.g. ocean heightmap).
    ReadbackTexture {
        console_va: u64,
        byte_len: u64,
    },

    // --- D3D12 fixed-function state (recorded as data, applied per draw) ---
    /// `RSSetViewports` (first viewport), as f32 bits: x, y, w, h, min z, max z.
    SetViewport([u32; 6]),
    /// `RSSetViewports` (multi-viewport, 2..=16 entries), as f32 bits.
    SetViewports(Box<[[u32; 6]]>),
    /// `RSSetScissorRects` (first rect): left, top, right, bottom.
    SetScissor([i32; 4]),
    /// `RSSetScissorRects` (multi-scissor, 2..=16 entries): left, top, right, bottom.
    SetScissors(Box<[[i32; 4]]>),
    SetStencilRef(u32),
    /// `OMSetFrontAndBackStencilRef`: front, back.
    SetFrontAndBackStencilRef(u32, u32),
    /// `OMSetBlendFactor`, as f32 bits.
    SetBlendFactor([u32; 4]),
    /// `IASetPrimitiveTopology`, as a `VkPrimitiveTopology` value.
    SetTopology(i32),
    /// An 8-bit index buffer (console `INDEX_TYPE` 2; needs
    /// `VK_KHR_index_type_uint8`).
    SetIndexBuffer8 {
        va: u64,
        size: u32,
    },
    /// `IASetIndexBuffer` (`va` 0: unbound).
    SetIndexBuffer {
        va: u64,
        size: u32,
        index32: bool,
    },
    /// `IASetVertexBuffers`: `(address, size, stride)` from `start_slot`.
    SetVertexBuffers {
        start_slot: u32,
        views: Vec<(u64, u32, u32)>,
    },
    /// The root signature's user-SGPR budget: `dwords` used, whether they
    /// spill to memory, and where the vertex-buffer table address goes.
    SetRootLayout {
        dwords: u32,
        spilled: bool,
        vertex_table_sgpr: u8,
        param_offsets: Vec<u16>,
        resource_heap_va: u64,
        sampler_heap_va: u64,
    },
    /// `OMSetRenderTargets`: colour targets and an optional depth target,
    /// as T#s over title memory (with Strata's trailer).
    BindTargets {
        colors: Vec<Option<[u32; 8]>>,
        depth: Option<[u32; 8]>,
    },
    /// `ClearRenderTargetView` / `ClearDepthStencilView` /
    /// `ClearUnorderedAccessView*` on an image: `color` as bits, `depth`
    /// as f32 bits.
    ClearImage {
        words: [u32; 8],
        aspects: ClearAspects,
        color: [u32; 4],
        depth: u32,
        stencil: u32,
    },
    /// Fills `len` bytes at `va` with a repeating `pattern` of `dwords`
    /// dwords (`ClearUnorderedAccessView*` on a buffer).
    FillMemory {
        va: u64,
        len: u64,
        pattern: [u32; 4],
        dwords: u8,
    },
    /// `CopyBufferRegion` / `CopyResource` of buffers / `ResolveQueryData`.
    CopyMemory {
        dst: u64,
        src: u64,
        len: u64,
    },
    /// `CopyTextureRegion` / `CopyResource` of textures.
    CopyTexture(Box<TextureCopy>),
    /// `EndQuery(TIMESTAMP)`: the GPU clock (ns) to `va` when executed.
    WriteTimestamp {
        va: u64,
    },
    /// A query result written when executed (occlusion queries report
    /// "visible": Strata does not count samples).
    WriteU64 {
        va: u64,
        value: u64,
    },
    /// `Wait32BitValueX` / `Wait64BitValueX(va, comparison, reference, mask, flags)`.
    WaitValue {
        va: u64,
        cmp: u32,
        reference: u64,
        mask: u64,
        wide: bool,
    },
    /// `SetPredication` (`va` 0: off): later draws and dispatches are
    /// skipped when the u64 at `va` is zero (`skip_if_zero`) or non-zero.
    SetPredication {
        va: u64,
        skip_if_zero: bool,
    },
    /// `ExecuteIndirect`.
    ExecuteIndirect {
        layout: std::sync::Arc<IndirectLayout>,
        max_count: u32,
        args_va: u64,
        count_va: u64,
    },
    /// `DispatchMesh` (amplification/mesh pipelines).
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    /// `BuildRaytracingAccelerationStructure`.
    BuildAccel(Box<AccelBuild>),
    /// `CopyRaytracingAccelerationStructure` (clone / compact).
    CopyAccel {
        dst: u64,
        src: u64,
    },
    /// `OMSetDepthBounds` (`min`, `max` as f32 bits).
    SetDepthBounds {
        min: u32,
        max: u32,
    },
    /// `SOSetTargets`: `(buffer_va, size_bytes, filled_size_va)` from `start_slot`.
    SetStreamOutputTargets {
        start_slot: u32,
        views: Vec<(u64, u64, u64)>,
    },
    /// `RSSetShadingRate`: fragment shading rate (width, height in pixels) and
    /// two combiner ops (`D3D12_SHADING_RATE_COMBINER`).
    SetShadingRate {
        width: u32,
        height: u32,
        combiners: [u32; 2],
    },
    /// `RSSetShadingRateImage`: GPU VA of the screen-space shading-rate image (0: none).
    SetShadingRateImage {
        va: u64,
    },
    /// `BeginQuery`: starts hardware occlusion / pipeline-statistics tracking into `va`.
    BeginQuery {
        va: u64,
        query_type: u32,
    },
    /// `EndQuery`: finalizes hardware query and writes result into `va`.
    EndQuery {
        va: u64,
        query_type: u32,
    },
    /// `DispatchRays`: DXR shader binding table ranges + dispatch dimensions.
    DispatchRays {
        /// `(start_address, size_in_bytes)` of the raygen shader record.
        raygen: (u64, u64),
        /// `(start_address, size_in_bytes, stride_in_bytes)` of the miss table.
        miss: (u64, u64, u64),
        /// `(start_address, size_in_bytes, stride_in_bytes)` of the hit-group table.
        hit: (u64, u64, u64),
        /// `(start_address, size_in_bytes, stride_in_bytes)` of the callable table.
        callable: (u64, u64, u64),
        width: u32,
        height: u32,
        depth: u32,
    },
    /// `ResolveSubresourceRegion`: resolves a sub-rectangle of an MSAA or
    /// compressed source surface into a destination surface.
    ResolveSubresourceRegion {
        dst: Surface,
        dst_origin: [u32; 2],
        src: Surface,
        /// `[left, top, width, height]` in texels.
        src_rect: [u32; 4],
        sample_count: u32,
        /// DXGI_FORMAT passed by the guest.
        format: u32,
        /// D3D12_RESOLVE_MODE (`0` = decompress, `1` = min, `2` = max, `3` = average).
        resolve_mode: u32,
    },
    /// `CopyTiles`: copies `tile_count` 64 KiB tiles between a tiled resource and a linear buffer.
    CopyTiles {
        tiled_va: u64,
        buffer_va: u64,
        tile_count: u32,
        tile_bytes: u32,
        to_tiled: bool,
        /// Starting tile coordinate `(x, y, z)` in the tiled subresource.
        start_coord: [u32; 3],
        /// Box region extent `(width, height, depth)` in tiles when `use_box` is true.
        region_extent: [u32; 3],
        use_box: bool,
        /// Tiles per row and per slice in the target subresource.
        row_tiles: u32,
        slice_tiles: u32,
    },
    /// `WriteSamplerFeedback`: records a sampled mip level into a sampler feedback map.
    WriteSamplerFeedback {
        target_va: u64,
        mip_level: u8,
        tile_x: u32,
        tile_y: u32,
    },
}

#[derive(Debug, Default)]
pub struct ThinCommandList {
    commands: Vec<ThinCommand>,
    bound_pipeline: Option<PipelineKey>,
    bound_rts: Vec<RenderTargetDesc>,
    /// Collected indirect draw clamps to execute in a single batched `clamp_indirect.slang` dispatch.
    pub hoisted_clamps: Vec<(u64, u32, u32)>,
    pub skipped_redundant_binds: usize,
    /// Pending `ExecuteIndirect` records eligible for adjacent merging.
    pub pending_indirects: Vec<crate::exec_opt::IndirectCallRecord>,
    /// Pending resource transitions eligible for barrier joining / aliasing skip.
    pub pending_transitions: Vec<crate::exec_opt::TransitionRecord>,
    /// Pending card compare/rehash spans (`STRATA_CARD_BATCH`).
    pub pending_card_spans: Vec<crate::exec_opt::CardCompareSpan>,
}

impl ThinCommandList {
    /// Merge adjacent compatible `ExecuteIndirect` calls in `pending_indirects`.
    pub fn flush_merged_indirects(&mut self) -> Vec<crate::exec_opt::IndirectCallRecord> {
        let raw = std::mem::take(&mut self.pending_indirects);
        crate::exec_opt::merge_adjacent_indirects(&raw)
    }

    /// Join adjacent barriers and filter committed-texture aliasing no-ops.
    pub fn flush_joined_barriers(&mut self) -> Vec<crate::exec_opt::TransitionRecord> {
        let raw = std::mem::take(&mut self.pending_transitions);
        crate::exec_opt::join_and_filter_barriers(&raw)
    }

    /// Batch adjacent card compare/rehash spans (`STRATA_CARD_BATCH`).
    pub fn flush_card_compare_batches(&mut self) -> Vec<crate::exec_opt::CardCompareSpan> {
        let raw = std::mem::take(&mut self.pending_card_spans);
        crate::exec_opt::batch_card_compare_spans(raw)
    }

    /// Compute a GPU-driven mesh draw amplification plan for `meshlet_count`.
    pub fn plan_mesh_amplification(
        meshlet_count: u32,
        instance_count: u32,
        meshlets_per_group: u32,
    ) -> crate::exec_opt::MeshAmplificationPlan {
        crate::exec_opt::MeshAmplificationPlan::plan(
            meshlet_count,
            instance_count,
            meshlets_per_group,
        )
    }
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_pipeline(&mut self, key: PipelineKey) {
        if self.bound_pipeline == Some(key) {
            self.skipped_redundant_binds += 1;
            return;
        }
        self.bound_pipeline = Some(key);
        self.commands.push(ThinCommand::BindPipeline(key));
    }

    pub fn set_render_targets(&mut self, rts: &[RenderTargetDesc]) {
        let sanitized: Vec<RenderTargetDesc> = rts
            .iter()
            .copied()
            .map(RenderTargetDesc::sanitized)
            .collect();
        if self.bound_rts == sanitized {
            self.skipped_redundant_binds += 1;
            return;
        }
        self.bound_rts = sanitized.clone();
        self.commands.push(ThinCommand::SetRenderTargets(sanitized));
    }

    pub fn push_sgprs(&mut self, offset_dw: u8, values: &[u32]) {
        self.commands.push(ThinCommand::PushUserSgprs {
            offset_dw,
            values: values.to_vec(),
        });
    }

    /// Record a compute dispatch, handling the console thread-count-vs-group-count
    /// flag. Counts are kept whole; execution splits them to the device limit.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32, wg_size: [u32; 3], is_thread_count: bool) {
        let (gx, gy, gz) = if is_thread_count {
            (
                x.div_ceil(wg_size[0].max(1)),
                y.div_ceil(wg_size[1].max(1)),
                z.div_ceil(wg_size[2].max(1)),
            )
        } else {
            (x, y, z)
        };
        self.commands.push(ThinCommand::Dispatch {
            x: gx,
            y: gy,
            z: gz,
            is_thread_count: false,
        });
    }

    /// Returns `true` if this command list recorded any GPU work (draws,
    /// dispatches, copies, clears, or hoisted clamps) so untouched empty lists can
    /// be skipped at queue submission.
    pub fn has_gpu_work(&self) -> bool {
        !self.commands.is_empty() || !self.hoisted_clamps.is_empty()
    }

    /// Record an indirect dispatch: `[x, y, z]` group counts at `args_va`.
    pub fn dispatch_indirect(&mut self, args_va: u64) {
        self.commands
            .push(ThinCommand::DispatchIndirect { args_va });
    }

    /// Record an indirect draw and hoist its clamp entry into `hoisted_clamps`
    /// so all indirect draws are clamped in a single pre-pass compute dispatch.
    pub fn draw_indirect(&mut self, args_bda: u64, max_verts: u32, max_inst: u32) {
        self.hoisted_clamps.push((args_bda, max_verts, max_inst));
        self.commands.push(ThinCommand::DrawIndirect {
            args_bda,
            max_verts,
            max_inst,
        });
    }

    pub fn draw_instanced(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        self.commands.push(ThinCommand::DrawInstanced {
            vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        });
    }

    pub fn draw_indexed_instanced(
        &mut self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        self.commands.push(ThinCommand::DrawIndexedInstanced {
            index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        });
    }

    pub fn resource_barrier(&mut self, resource_va: u64, state_before: u32, state_after: u32) {
        self.commands.push(ThinCommand::ResourceBarrier {
            resource_va,
            state_before,
            state_after,
        });
    }

    pub fn copy_buffer_region(
        &mut self,
        dst_va: u64,
        dst_offset: u64,
        src_va: u64,
        src_offset: u64,
        num_bytes: u64,
    ) {
        self.commands.push(ThinCommand::CopyBufferRegion {
            dst_va,
            dst_offset,
            src_va,
            src_offset,
            num_bytes,
        });
    }

    pub fn reset(&mut self) {
        self.commands.clear();
        self.bound_pipeline = None;
        self.bound_rts.clear();
        self.hoisted_clamps.clear();
    }

    /// Appends any command as is (state and copy commands need no
    /// recording-time work).
    pub fn push(&mut self, cmd: ThinCommand) {
        self.commands.push(cmd);
    }

    pub fn schedule_texture_readback(&mut self, console_va: u64, byte_len: u64) {
        self.commands.push(ThinCommand::ReadbackTexture {
            console_va,
            byte_len,
        });
    }

    pub fn commands(&self) -> &[ThinCommand] {
        &self.commands
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_transition_chains_and_same_state_dependencies() {
        let mut list = ThinCommandList::new();
        let barriers = [
            (0x1000, 0x8, 0x8),   // same-state write dependency
            (0x2000, 0x40, 0x40), // same-state read dependency
            (0x3000, 0x1, 0x4),
            (0x3000, 0x4, 0x1), // round trip must retain both transitions
            (0x4000, 0x1, 0x4),
            (0x4000, 0x4, 0x40), // intermediate state must not disappear
            (0x5000, 0x8000_0000, 0x8000_0000), // unknown state
        ];
        for &(va, before, after) in &barriers {
            list.resource_barrier(va, before, after);
        }
        list.dispatch(1, 1, 1, [1, 1, 1], false);
        list.resource_barrier(0x4000, 0x40, 0x4);

        // The commands are replayed as they stand here.
        let ops = list.commands();
        assert_eq!(ops.len(), barriers.len() + 2);
        for (op, &(va, before, after)) in ops.iter().zip(&barriers) {
            assert!(matches!(op, ThinCommand::ResourceBarrier {
                resource_va, state_before, state_after
            } if (*resource_va, *state_before, *state_after) == (va, before, after)));
        }
        assert!(matches!(ops[barriers.len()], ThinCommand::Dispatch { .. }));
        assert!(matches!(
            ops[barriers.len() + 1],
            ThinCommand::ResourceBarrier {
                resource_va: 0x4000,
                state_before: 0x40,
                state_after: 0x4
            }
        ));
    }

    #[test]
    fn deduplicates_binds_sanitizes_int_rt_and_hoists_clamps() {
        let mut list = ThinCommandList::new();
        list.bind_pipeline(PipelineKey(7));
        list.bind_pipeline(PipelineKey(7)); // redundant

        let int_rt = RenderTargetDesc {
            console_va: 0x2000_0000,
            format_is_integer: true,
            blend_enabled: true, // invalid in Vulkan/D3D12
        };
        list.set_render_targets(&[int_rt]);
        list.set_render_targets(&[int_rt]); // redundant

        list.dispatch(128, 1, 1, [64, 1, 1], true); // 128 threads -> 2 groups
        list.draw_indirect(0x7F00_1000, 10_000, 64);

        assert_eq!(list.skipped_redundant_binds, 2);
        assert_eq!(list.hoisted_clamps.len(), 1);
        match &list.commands()[1] {
            ThinCommand::SetRenderTargets(rts) => assert!(!rts[0].blend_enabled),
            _ => panic!("expected sanitized RT"),
        }
        match &list.commands()[2] {
            ThinCommand::Dispatch { x, .. } => assert_eq!(*x, 2),
            _ => panic!("expected thread-count converted dispatch"),
        }
    }

    #[test]
    fn recording_preserves_large_dispatch_counts_for_replay() {
        let mut list = ThinCommandList::new();
        list.dispatch(100_000, 1, 1, [1, 1, 1], false);
        assert_eq!(
            list.commands()[0],
            ThinCommand::Dispatch {
                x: 100_000,
                y: 1,
                z: 1,
                is_thread_count: false
            }
        );
    }
}

// ============================================================================
// Host Command-List Reuse During Thin Replay (Item 6: STRATA_LIST_CREATE_POOL)
// & Bake-Draw Immediate Translation (Item 12: STRATA_THIN_BAKE)
// ============================================================================

/// Whether host command-list reuse during thin replay is enabled
/// (`STRATA_LIST_CREATE_POOL`, default on).
pub fn list_create_pool_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_LIST_CREATE_POOL").is_none_or(|v| v.trim() != "0")
}

pub fn list_create_pool_enabled() -> bool {
    list_create_pool_enabled_from(|k| crate::envx::var(k).ok())
}

/// Idle pool of host command lists reused during thin-replay materialization
/// (`STRATA_LIST_CREATE_POOL`).
#[derive(Debug)]
pub struct ListCreatePool {
    pub enabled: bool,
    pub max_idle: usize,
    idle: Vec<ThinCommandList>,
    pub reuses: u64,
    pub allocations: u64,
}

impl Default for ListCreatePool {
    fn default() -> Self {
        Self::new(list_create_pool_enabled(), 32)
    }
}

impl ListCreatePool {
    pub fn new(enabled: bool, max_idle: usize) -> Self {
        Self {
            enabled,
            max_idle: max_idle.max(1),
            idle: Vec::new(),
            reuses: 0,
            allocations: 0,
        }
    }

    pub fn acquire(&mut self) -> ThinCommandList {
        if self.enabled
            && let Some(mut list) = self.idle.pop()
        {
            list.reset();
            self.reuses += 1;
            return list;
        }
        self.allocations += 1;
        ThinCommandList::new()
    }

    pub fn release(&mut self, mut list: ThinCommandList) {
        if self.enabled && self.idle.len() < self.max_idle {
            list.reset();
            self.idle.push(list);
        }
    }

    pub fn idle_len(&self) -> usize {
        self.idle.len()
    }
}

/// Whether character/clothing bake draws are translated synchronously at the
/// title's call (`STRATA_THIN_BAKE`, default on).
pub fn thin_bake_enabled_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    get("STRATA_THIN_BAKE").is_none_or(|v| v.trim() != "0")
}

pub fn thin_bake_enabled() -> bool {
    thin_bake_enabled_from(|k| crate::envx::var(k).ok())
}

/// Classifies whether a draw targets a character/clothing texture bake render
/// target and must be translated immediately rather than deferred on a thin list.
#[inline]
pub fn should_translate_bake_immediately(
    thin_bake_enabled: bool,
    is_offscreen_rt: bool,
    rt_is_square_pow2: bool,
    has_depth_stencil: bool,
) -> bool {
    thin_bake_enabled && is_offscreen_rt && rt_is_square_pow2 && !has_depth_stencil
}

#[cfg(test)]
mod pool_and_bake_tests {
    use super::*;

    #[test]
    fn list_create_pool_reuses_idle_lists() {
        let mut pool = ListCreatePool::new(true, 4);
        let l1 = pool.acquire();
        assert_eq!(pool.allocations, 1);
        assert_eq!(pool.reuses, 0);
        pool.release(l1);
        assert_eq!(pool.idle_len(), 1);
        let _l2 = pool.acquire();
        assert_eq!(pool.reuses, 1);
    }

    #[test]
    fn thin_bake_classifies_character_bake_draws_for_immediate_translation() {
        assert!(should_translate_bake_immediately(true, true, true, false));
        assert!(!should_translate_bake_immediately(false, true, true, false));
        assert!(!should_translate_bake_immediately(true, true, true, true));
    }
}

// ============================================================================
// Item 1.15: Host Command-List leave_open / still_left_open Reuse (STRATA_FRESH_OPEN)
// ============================================================================

/// Returns whether forcing a fresh open on every host command list is enabled
/// (`STRATA_FRESH_OPEN=1` or `SCARLETT_FRESH_OPEN=1`, default `false` so `leave_open`
/// reuse is active, Item 1.15).
pub fn fresh_open_enabled_from<F: Fn(&str) -> Option<String>>(get: F) -> bool {
    get("STRATA_FRESH_OPEN")
        .or_else(|| get("SCARLETT_FRESH_OPEN"))
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
}

pub fn fresh_open_enabled() -> bool {
    fresh_open_enabled_from(|k| crate::envx::var(k).ok())
}

/// Tracks host command-list `leave_open` / `still_left_open` reuse across compatible
/// boundaries (with the `+2` title-call-count fix) to avoid redundant close + double-reset
/// on ~214 host command lists per frame (Item 1.15).
#[derive(Debug, Default, Clone)]
pub struct HostCommandListOpenReuse {
    pub fresh_open: bool,
    still_left_open: bool,
    pub title_call_count: u64,
    pub closes_avoided: u64,
    pub resets_performed: u64,
}

impl HostCommandListOpenReuse {
    pub fn new(fresh_open: bool) -> Self {
        Self {
            fresh_open,
            still_left_open: false,
            title_call_count: 0,
            closes_avoided: 0,
            resets_performed: 0,
        }
    }

    /// Marks the end of a compatible recording boundary. When `!fresh_open`, leaves the
    /// host command list open (`still_left_open = true`) and adds `+2` to `title_call_count`
    /// to account for the skipped close + reopen boundary.
    pub fn leave_open(&mut self) -> bool {
        if self.fresh_open {
            self.still_left_open = false;
            false
        } else {
            self.still_left_open = true;
            self.closes_avoided += 1;
            self.title_call_count += 2;
            true
        }
    }

    /// Prepares the host command list for the next recording slice. Returns `true` if
    /// it was `still_left_open` and reused without a close + double-reset.
    pub fn begin_or_reuse(&mut self) -> bool {
        if self.still_left_open && !self.fresh_open {
            self.still_left_open = false;
            true
        } else {
            self.resets_performed += 1;
            false
        }
    }

    pub fn is_still_left_open(&self) -> bool {
        self.still_left_open
    }
}

#[cfg(test)]
mod host_leave_open_tests {
    use super::*;

    #[test]
    fn host_command_list_leave_open_avoids_double_reset() {
        let mut reuse = HostCommandListOpenReuse::new(false);
        assert!(!reuse.begin_or_reuse()); // initial open -> reset
        assert_eq!(reuse.resets_performed, 1);

        assert!(reuse.leave_open());
        assert!(reuse.is_still_left_open());
        assert_eq!(reuse.title_call_count, 2);
        assert!(reuse.begin_or_reuse()); // reused without reset!
        assert_eq!(reuse.resets_performed, 1);
        assert_eq!(reuse.closes_avoided, 1);

        // When SCARLETT_FRESH_OPEN=1, leave_open is disabled.
        let mut fresh = HostCommandListOpenReuse::new(true);
        assert!(!fresh.leave_open());
        assert!(!fresh.begin_or_reuse());
        assert_eq!(fresh.resets_performed, 1);
    }

    #[test]
    fn untouched_thin_command_list_reports_no_gpu_work() {
        let mut list = ThinCommandList::new();
        assert!(!list.has_gpu_work());
        list.dispatch(1, 1, 1, [1, 1, 1], false);
        assert!(list.has_gpu_work());
    }
}
