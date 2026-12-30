//! Console `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` (topology 17) emulation.
//!
//! Xbox Series titles use 3-vertex rectangles `(v0, v1, v2)` for fullscreen
//! passes, decals, and UI quads; Vulkan has no `RECT_LIST` topology. Each
//! 3-vertex rect expands into 2 triangles (6 vertices) or a 4-vertex triangle
//! strip with the implicit 4th corner `v3 = a + b - corner` opposite the
//! longest edge (hypotenuse).

/// `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` constant value (`DI_PT_RECTLIST = 0x11`).
pub const RECTLIST_TOPOLOGY_ID: u32 = 17;

/// Expands 3-vertex screen-space rectangles into 6-vertex triangle lists,
/// synthesizing the 4th corner `v3 = v1 + v2 - v0` for each rectangle.
pub fn expand_rect_list_positions(rects: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity((rects.len() / 3) * 6);
    for tri in rects.chunks_exact(3) {
        let [v0, v1, v2] = [tri[0], tri[1], tri[2]];
        let v3 = [
            v1[0] + v2[0] - v0[0],
            v1[1] + v2[1] - v0[1],
            v1[2] + v2[2] - v0[2],
            v1[3] + v2[3] - v0[3],
        ];
        out.extend_from_slice(&[v0, v1, v2, v2, v1, v3]);
    }
    out
}

/// Expands a `RectList` draw's vertex count into the corresponding
/// `TriangleList` vertex count (`(verts / 3) * 6`).
pub fn expanded_vertex_count(rect_vertex_count: u32) -> u32 {
    (rect_vertex_count / 3) * 6
}

/// Generates triangle-list indices mapping each 3-vertex rect `(i, i+1, i+2)`
/// into two triangles when vertex attributes are fetched via BDA with an
/// expanded 4th corner slot at `base + 3`.
pub fn expand_rect_list_indices(rect_count: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(rect_count as usize * 6);
    for r in 0..rect_count {
        let b = r * 4;
        out.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 1, b + 3]);
    }
    out
}

/// `ThinCommand::SetTopology` value marking a `RECTLIST` draw (Vulkan has no
/// rect topology; the draw runs as a triangle list through
/// [`emit_rectlist_gs_spirv`]).
pub const RECTLIST_VK_MARKER: i32 = -(RECTLIST_TOPOLOGY_ID as i32);

/// `Location`s of a vertex shader's `vec4` output variables (its parameter
/// exports), ascending.
pub fn vs_param_locations(spirv: &[u32]) -> Vec<u32> {
    let mut locations = crate::fast_hash::HashMap::default();
    let mut outputs = Vec::new();
    let mut at = 5;
    while at < spirv.len() {
        let word = spirv[at];
        let (count, op) = ((word >> 16) as usize, word & 0xFFFF);
        if count == 0 || at + count > spirv.len() {
            break;
        }
        let ops = &spirv[at + 1..at + count];
        match op {
            // OpDecorate %id Location n
            71 if ops.len() >= 3 && ops[1] == 30 => {
                locations.insert(ops[0], ops[2]);
            }
            // OpVariable %ty %id Output
            59 if ops.len() >= 3 && ops[2] == 3 => outputs.push(ops[1]),
            _ => {}
        }
        at += count;
    }
    let mut out: Vec<u32> = outputs
        .iter()
        .filter_map(|id| locations.get(id).copied())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// A SPIR-V 1.6 geometry shader turning each `RECTLIST` rectangle (a
/// triangle `v0, v1, v2` from the vertex shader, with any of the three
/// vertices as the right-angle corner) into a 4-vertex triangle strip with
/// the opposite corner `v3 = a + b - corner` for the position and every
/// `vec4` parameter at `locations` — the fourth corner the console
/// Whether NaN-marked `RECTLIST` primitives emit zero vertices
/// (`STRATA_RECT_SKIP`, default on; `0` disables).
pub fn rect_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_RECT_SKIP")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Emits a `RECTLIST` geometry shader using [`rect_skip_enabled()`] for NaN culling.
pub fn emit_rectlist_gs_spirv(locations: &[u32]) -> Vec<u32> {
    emit_rectlist_gs_spirv_with_skip(locations, rect_skip_enabled())
}

/// Emits a `RECTLIST` geometry shader; when `skip_nan` is true, primitives
/// whose corner XY positions contain NaN emit 0 vertices and return.
pub fn emit_rectlist_gs_spirv_with_skip(locations: &[u32], skip_nan: bool) -> Vec<u32> {
    let mut next = 1u32;
    let mut id = || {
        let v = next;
        next += 1;
        v
    };
    fn inst(buf: &mut Vec<u32>, op: u32, operands: &[u32]) {
        buf.push(((1 + operands.len() as u32) << 16) | op);
        buf.extend_from_slice(operands);
    }
    let (main, void, fn_ty, f32_ty, vec4, bool_ty, bvec4, u32_ty) =
        (id(), id(), id(), id(), id(), id(), id(), id());
    let (c0, c1, c2, c3) = (id(), id(), id(), id());
    let (arr3, ptr_in_arr, ptr_in_v4, ptr_out_v4) = (id(), id(), id(), id());
    // Attribute 0 is the position; then one per parameter location.
    let attrs: Vec<(Option<u32>, u32, u32)> = std::iter::once(None)
        .chain(locations.iter().copied().map(Some))
        .map(|loc| (loc, id(), id()))
        .collect();
    let label = id();

    let mut body = Vec::new();
    let mut raw_inputs = Vec::with_capacity(attrs.len());
    for &(_, input, _) in &attrs {
        let mut corners = [0u32; 3];
        for (k, c) in [c0, c1, c2].into_iter().enumerate() {
            let (ptr, val) = (id(), id());
            inst(&mut body, 65, &[ptr_in_v4, ptr, input, c]); // OpAccessChain
            inst(&mut body, 61, &[vec4, val, ptr]); // OpLoad
            corners[k] = val;
        }
        raw_inputs.push(corners);
    }

    // Identify which vertex of (v0, v1, v2) sits opposite the longest XY edge
    // (the hypotenuse), so titles submitting (TL, BL, BR) or (TL, BL, TR) or
    // any right-angle corner all synthesize the exact opposite rectangle corner.
    let [p0, p1, p2] = raw_inputs[0];
    let mut extract_xy = |body: &mut Vec<u32>, p: u32| -> (u32, u32) {
        let (x, y) = (id(), id());
        inst(body, 81, &[f32_ty, x, p, 0]); // OpCompositeExtract .x
        inst(body, 81, &[f32_ty, y, p, 1]); // OpCompositeExtract .y
        (x, y)
    };
    let (x0, y0) = extract_xy(&mut body, p0);
    let (x1, y1) = extract_xy(&mut body, p1);
    let (x2, y2) = extract_xy(&mut body, p2);
    let nan_blocks = if skip_nan {
        let mut nan_flags = Vec::with_capacity(6);
        for coord in [x0, y0, x1, y1, x2, y2] {
            let flag = id();
            inst(&mut body, 156, &[bool_ty, flag, coord]); // OpIsNan
            nan_flags.push(flag);
        }
        let mut any_nan = nan_flags[0];
        for &flag in &nan_flags[1..] {
            let next_or = id();
            inst(&mut body, 166, &[bool_ty, next_or, any_nan, flag]); // OpLogicalOr
            any_nan = next_or;
        }
        let (emit_lbl, merge_lbl) = (id(), id());
        inst(&mut body, 247, &[merge_lbl, 0]); // OpSelectionMerge None
        inst(&mut body, 250, &[any_nan, merge_lbl, emit_lbl]); // OpBranchConditional
        inst(&mut body, 248, &[emit_lbl]); // OpLabel emit_blk
        Some(merge_lbl)
    } else {
        None
    };
    let mut dist2 = |body: &mut Vec<u32>, ax: u32, ay: u32, bx: u32, by: u32| -> u32 {
        let (dx, dy, dx2, dy2, d2) = (id(), id(), id(), id(), id());
        inst(body, 131, &[f32_ty, dx, ax, bx]); // OpFSub
        inst(body, 131, &[f32_ty, dy, ay, by]); // OpFSub
        inst(body, 133, &[f32_ty, dx2, dx, dx]); // OpFMul
        inst(body, 133, &[f32_ty, dy2, dy, dy]); // OpFMul
        inst(body, 129, &[f32_ty, d2, dx2, dy2]); // OpFAdd
        d2
    };
    let d01 = dist2(&mut body, x0, y0, x1, y1);
    let d12 = dist2(&mut body, x1, y1, x2, y2);
    let d20 = dist2(&mut body, x2, y2, x0, y0);

    let (ge_12_01, ge_12_20, is_v0, not_v0, ge_20_01, is_v1) = (id(), id(), id(), id(), id(), id());
    inst(&mut body, 190, &[bool_ty, ge_12_01, d12, d01]); // OpFOrdGreaterThanEqual
    inst(&mut body, 190, &[bool_ty, ge_12_20, d12, d20]); // OpFOrdGreaterThanEqual
    inst(&mut body, 167, &[bool_ty, is_v0, ge_12_01, ge_12_20]); // OpLogicalAnd
    inst(&mut body, 168, &[bool_ty, not_v0, is_v0]); // OpLogicalNot
    inst(&mut body, 190, &[bool_ty, ge_20_01, d20, d01]); // OpFOrdGreaterThanEqual
    inst(&mut body, 167, &[bool_ty, is_v1, not_v0, ge_20_01]); // OpLogicalAnd

    let (b4_v0, b4_v1) = (id(), id());
    inst(&mut body, 80, &[bvec4, b4_v0, is_v0, is_v0, is_v0, is_v0]); // OpCompositeConstruct
    inst(&mut body, 80, &[bvec4, b4_v1, is_v1, is_v1, is_v1, is_v1]); // OpCompositeConstruct

    let mut strip_attrs = Vec::with_capacity(attrs.len());
    for [v0, v1, v2] in raw_inputs {
        let mut opposite = |a: u32, b: u32, corner: u32| -> u32 {
            let (sum, res) = (id(), id());
            inst(&mut body, 129, &[vec4, sum, a, b]); // OpFAdd
            inst(&mut body, 131, &[vec4, res, sum, corner]); // OpFSub
            res
        };
        let v3_0 = opposite(v1, v2, v0);
        let v3_1 = opposite(v0, v2, v1);
        let v3_2 = opposite(v0, v1, v2);
        let (v3_12, v3) = (id(), id());
        inst(&mut body, 169, &[vec4, v3_12, b4_v1, v3_1, v3_2]); // OpSelect
        inst(&mut body, 169, &[vec4, v3, b4_v0, v3_0, v3_12]); // OpSelect

        // Preserve input winding across the 4-vertex strip for all 3 corner cases:
        //   v0 corner: (v0, v1, v2, v3)
        //   v1 corner: (v0, v1, v3, v2)
        //   v2 corner: (v3, v1, v0, v2)
        let (s0_12, s0, s2_12, s2, s3) = (id(), id(), id(), id(), id());
        inst(&mut body, 169, &[vec4, s0_12, b4_v1, v0, v3]); // OpSelect
        inst(&mut body, 169, &[vec4, s0, b4_v0, v0, s0_12]); // OpSelect
        inst(&mut body, 169, &[vec4, s2_12, b4_v1, v3, v0]); // OpSelect
        inst(&mut body, 169, &[vec4, s2, b4_v0, v2, s2_12]); // OpSelect
        inst(&mut body, 169, &[vec4, s3, b4_v0, v3, v2]); // OpSelect
        strip_attrs.push([s0, v1, s2, s3]);
    }

    for k in 0..4 {
        for (&(_, _, output), corners) in attrs.iter().zip(&strip_attrs) {
            inst(&mut body, 62, &[output, corners[k]]); // OpStore
        }
        inst(&mut body, 218, &[]); // OpEmitVertex
    }
    inst(&mut body, 219, &[]); // OpEndPrimitive
    if let Some(merge_lbl) = nan_blocks {
        inst(&mut body, 249, &[merge_lbl]); // OpBranch merge_lbl
        inst(&mut body, 248, &[merge_lbl]); // OpLabel merge_lbl
    }

    let mut w = vec![0x0723_0203, 0x0001_0600, 0x0053_5452, 0, 0];
    inst(&mut w, 17, &[1]); // Capability Shader
    inst(&mut w, 17, &[2]); // Capability Geometry
    inst(&mut w, 14, &[0, 1]); // MemoryModel Logical GLSL450
    let mut entry = vec![3, main, u32::from_le_bytes(*b"main"), 0];
    for &(_, i, o) in &attrs {
        entry.extend_from_slice(&[i, o]);
    }
    inst(&mut w, 15, &entry);
    inst(&mut w, 16, &[main, 22]); // Triangles
    inst(&mut w, 16, &[main, 0, 1]); // Invocations 1
    inst(&mut w, 16, &[main, 29]); // OutputTriangleStrip
    inst(&mut w, 16, &[main, 26, 4]); // OutputVertices 4
    for &(loc, i, o) in &attrs {
        match loc {
            None => {
                inst(&mut w, 71, &[i, 11, 0]); // BuiltIn Position
                inst(&mut w, 71, &[o, 11, 0]);
            }
            Some(n) => {
                inst(&mut w, 71, &[i, 30, n]); // Location
                inst(&mut w, 71, &[o, 30, n]);
            }
        }
    }
    inst(&mut w, 19, &[void]);
    inst(&mut w, 33, &[fn_ty, void]);
    inst(&mut w, 22, &[f32_ty, 32]);
    inst(&mut w, 23, &[vec4, f32_ty, 4]);
    inst(&mut w, 20, &[bool_ty]);
    inst(&mut w, 23, &[bvec4, bool_ty, 4]);
    inst(&mut w, 21, &[u32_ty, 32, 0]);
    for (c, v) in [(c0, 0), (c1, 1), (c2, 2), (c3, 3)] {
        inst(&mut w, 43, &[u32_ty, c, v]);
    }
    inst(&mut w, 28, &[arr3, vec4, c3]); // OpTypeArray vec4[3]
    inst(&mut w, 32, &[ptr_in_arr, 1, arr3]);
    inst(&mut w, 32, &[ptr_in_v4, 1, vec4]);
    inst(&mut w, 32, &[ptr_out_v4, 3, vec4]);
    for &(_, i, o) in &attrs {
        inst(&mut w, 59, &[ptr_in_arr, i, 1]);
        inst(&mut w, 59, &[ptr_out_v4, o, 3]);
    }
    inst(&mut w, 54, &[void, main, 0, fn_ty]);
    inst(&mut w, 248, &[label]);
    w.extend_from_slice(&body);
    inst(&mut w, 253, &[]); // OpReturn
    inst(&mut w, 56, &[]); // OpFunctionEnd
    w[3] = next;
    w
}

/// Options for [`emit_rectlist_gs_spirv_with_options`] covering these edge cases: -
/// `two_triangles`: emit 6 vertices (2 independent triangles) instead of a 4-vertex triangle strip
/// when the pixel shader reads `SV_Barycentrics` or per-vertex attributes. -
/// `forward_primitive_id`: forward `BuiltIn PrimitiveId` from input to output. - `flat_locations`:
/// parameter locations whose value should be copied from input vertex 0 (provoking vertex) rather
/// than linearly extrapolated.
#[derive(Debug, Clone, Default)]
pub struct RectlistOptions {
    pub two_triangles: bool,
    pub forward_primitive_id: bool,
    pub flat_locations: Vec<u32>,
}

/// Extended `RECTLIST` geometry shader supporting 6-vertex 2-triangle output,
/// `SV_PrimitiveID` forwarding, and flat provoking-vertex attribute copying.
pub fn emit_rectlist_gs_spirv_with_options(locations: &[u32], opts: &RectlistOptions) -> Vec<u32> {
    if !opts.two_triangles && !opts.forward_primitive_id && opts.flat_locations.is_empty() {
        return emit_rectlist_gs_spirv(locations);
    }
    let mut next = 1u32;
    let mut id = || {
        let v = next;
        next += 1;
        v
    };
    fn inst(buf: &mut Vec<u32>, op: u32, operands: &[u32]) {
        buf.push(((1 + operands.len() as u32) << 16) | op);
        buf.extend_from_slice(operands);
    }
    let (main, void, fn_ty, f32_ty, vec4, bool_ty, bvec4, u32_ty) =
        (id(), id(), id(), id(), id(), id(), id(), id());
    let (c0, c1, c2, c3) = (id(), id(), id(), id());
    let (arr3, ptr_in_arr, ptr_in_v4, ptr_out_v4) = (id(), id(), id(), id());
    let (ptr_in_u32, ptr_out_u32, prim_in, prim_out) = if opts.forward_primitive_id {
        (Some(id()), Some(id()), Some(id()), Some(id()))
    } else {
        (None, None, None, None)
    };
    let attrs: Vec<(Option<u32>, u32, u32)> = std::iter::once(None)
        .chain(locations.iter().copied().map(Some))
        .map(|loc| (loc, id(), id()))
        .collect();
    let label = id();

    let mut body = Vec::new();
    let mut raw_inputs = Vec::with_capacity(attrs.len());
    for &(_, input, _) in &attrs {
        let mut corners = [0u32; 3];
        for (k, c) in [c0, c1, c2].into_iter().enumerate() {
            let (ptr, val) = (id(), id());
            inst(&mut body, 65, &[ptr_in_v4, ptr, input, c]);
            inst(&mut body, 61, &[vec4, val, ptr]);
            corners[k] = val;
        }
        raw_inputs.push(corners);
    }
    let prim_val = if let Some(pi) = prim_in {
        let v = id();
        inst(&mut body, 61, &[u32_ty, v, pi]);
        Some(v)
    } else {
        None
    };

    let [p0, p1, p2] = raw_inputs[0];
    let mut extract_xy = |body: &mut Vec<u32>, p: u32| -> (u32, u32) {
        let (x, y) = (id(), id());
        inst(body, 81, &[f32_ty, x, p, 0]);
        inst(body, 81, &[f32_ty, y, p, 1]);
        (x, y)
    };
    let (x0, y0) = extract_xy(&mut body, p0);
    let (x1, y1) = extract_xy(&mut body, p1);
    let (x2, y2) = extract_xy(&mut body, p2);
    let skip_nan = rect_skip_enabled();
    let nan_blocks = if skip_nan {
        let mut nan_flags = Vec::with_capacity(6);
        for coord in [x0, y0, x1, y1, x2, y2] {
            let flag = id();
            inst(&mut body, 156, &[bool_ty, flag, coord]); // OpIsNan
            nan_flags.push(flag);
        }
        let mut any_nan = nan_flags[0];
        for &flag in &nan_flags[1..] {
            let next_or = id();
            inst(&mut body, 166, &[bool_ty, next_or, any_nan, flag]); // OpLogicalOr
            any_nan = next_or;
        }
        let (emit_lbl, merge_lbl) = (id(), id());
        inst(&mut body, 247, &[merge_lbl, 0]); // OpSelectionMerge None
        inst(&mut body, 250, &[any_nan, merge_lbl, emit_lbl]); // OpBranchConditional
        inst(&mut body, 248, &[emit_lbl]); // OpLabel emit_blk
        Some(merge_lbl)
    } else {
        None
    };
    let mut dist2 = |body: &mut Vec<u32>, ax: u32, ay: u32, bx: u32, by: u32| -> u32 {
        let (dx, dy, dx2, dy2, d2) = (id(), id(), id(), id(), id());
        inst(body, 131, &[f32_ty, dx, ax, bx]);
        inst(body, 131, &[f32_ty, dy, ay, by]);
        inst(body, 133, &[f32_ty, dx2, dx, dx]);
        inst(body, 133, &[f32_ty, dy2, dy, dy]);
        inst(body, 129, &[f32_ty, d2, dx2, dy2]);
        d2
    };
    let d01 = dist2(&mut body, x0, y0, x1, y1);
    let d12 = dist2(&mut body, x1, y1, x2, y2);
    let d20 = dist2(&mut body, x2, y2, x0, y0);

    let (ge_12_01, ge_12_20, is_v0, not_v0, ge_20_01, is_v1) = (id(), id(), id(), id(), id(), id());
    inst(&mut body, 190, &[bool_ty, ge_12_01, d12, d01]);
    inst(&mut body, 190, &[bool_ty, ge_12_20, d12, d20]);
    inst(&mut body, 167, &[bool_ty, is_v0, ge_12_01, ge_12_20]);
    inst(&mut body, 168, &[bool_ty, not_v0, is_v0]);
    inst(&mut body, 190, &[bool_ty, ge_20_01, d20, d01]);
    inst(&mut body, 167, &[bool_ty, is_v1, not_v0, ge_20_01]);

    let (b4_v0, b4_v1) = (id(), id());
    inst(&mut body, 80, &[bvec4, b4_v0, is_v0, is_v0, is_v0, is_v0]);
    inst(&mut body, 80, &[bvec4, b4_v1, is_v1, is_v1, is_v1, is_v1]);

    let mut strip_attrs = Vec::with_capacity(attrs.len());
    for (&(loc, _, _), &[v0, v1, v2]) in attrs.iter().zip(&raw_inputs) {
        if let Some(l) = loc
            && opts.flat_locations.contains(&l)
        {
            strip_attrs.push([v0, v0, v0, v0]);
            continue;
        }
        let mut opposite = |a: u32, b: u32, corner: u32| -> u32 {
            let (sum, res) = (id(), id());
            inst(&mut body, 129, &[vec4, sum, a, b]);
            inst(&mut body, 131, &[vec4, res, sum, corner]);
            res
        };
        let v3_0 = opposite(v1, v2, v0);
        let v3_1 = opposite(v0, v2, v1);
        let v3_2 = opposite(v0, v1, v2);
        let (v3_12, v3) = (id(), id());
        inst(&mut body, 169, &[vec4, v3_12, b4_v1, v3_1, v3_2]);
        inst(&mut body, 169, &[vec4, v3, b4_v0, v3_0, v3_12]);

        let (s0_12, s0, s2_12, s2, s3) = (id(), id(), id(), id(), id());
        inst(&mut body, 169, &[vec4, s0_12, b4_v1, v0, v3]);
        inst(&mut body, 169, &[vec4, s0, b4_v0, v0, s0_12]);
        inst(&mut body, 169, &[vec4, s2_12, b4_v1, v3, v0]);
        inst(&mut body, 169, &[vec4, s2, b4_v0, v2, s2_12]);
        inst(&mut body, 169, &[vec4, s3, b4_v0, v3, v2]);
        strip_attrs.push([s0, v1, s2, s3]);
    }

    if opts.two_triangles {
        for tri in [[0usize, 1, 2], [2, 1, 3]] {
            for k in tri {
                for (&(_, _, output), corners) in attrs.iter().zip(&strip_attrs) {
                    inst(&mut body, 62, &[output, corners[k]]);
                }
                if let (Some(po), Some(pv)) = (prim_out, prim_val) {
                    inst(&mut body, 62, &[po, pv]);
                }
                inst(&mut body, 218, &[]);
            }
            inst(&mut body, 219, &[]);
        }
    } else {
        for k in 0..4 {
            for (&(_, _, output), corners) in attrs.iter().zip(&strip_attrs) {
                inst(&mut body, 62, &[output, corners[k]]);
            }
            if let (Some(po), Some(pv)) = (prim_out, prim_val) {
                inst(&mut body, 62, &[po, pv]);
            }
            inst(&mut body, 218, &[]);
        }
        inst(&mut body, 219, &[]);
    }
    if let Some(merge_lbl) = nan_blocks {
        inst(&mut body, 249, &[merge_lbl]); // OpBranch merge_lbl
        inst(&mut body, 248, &[merge_lbl]); // OpLabel merge_lbl
    }

    let mut w = vec![0x0723_0203, 0x0001_0600, 0x0053_5452, 0, 0];
    inst(&mut w, 17, &[1]); // Capability Shader
    inst(&mut w, 17, &[2]); // Capability Geometry
    inst(&mut w, 14, &[0, 1]); // MemoryModel Logical GLSL450
    let mut entry = vec![3, main, u32::from_le_bytes(*b"main"), 0];
    for &(_, i, o) in &attrs {
        entry.extend_from_slice(&[i, o]);
    }
    if let (Some(pi), Some(po)) = (prim_in, prim_out) {
        entry.extend_from_slice(&[pi, po]);
    }
    inst(&mut w, 15, &entry);
    inst(&mut w, 16, &[main, 22]); // Triangles
    inst(&mut w, 16, &[main, 0, 1]); // Invocations 1
    inst(&mut w, 16, &[main, 29]); // OutputTriangleStrip
    inst(
        &mut w,
        16,
        &[main, 26, if opts.two_triangles { 6 } else { 4 }],
    );
    for &(loc, i, o) in &attrs {
        match loc {
            None => {
                inst(&mut w, 71, &[i, 11, 0]);
                inst(&mut w, 71, &[o, 11, 0]);
            }
            Some(n) => {
                inst(&mut w, 71, &[i, 30, n]);
                inst(&mut w, 71, &[o, 30, n]);
            }
        }
    }
    if let (Some(pi), Some(po)) = (prim_in, prim_out) {
        inst(&mut w, 71, &[pi, 11, 7]); // BuiltIn PrimitiveId
        inst(&mut w, 71, &[po, 11, 7]);
    }
    inst(&mut w, 19, &[void]);
    inst(&mut w, 33, &[fn_ty, void]);
    inst(&mut w, 22, &[f32_ty, 32]);
    inst(&mut w, 23, &[vec4, f32_ty, 4]);
    inst(&mut w, 20, &[bool_ty]);
    inst(&mut w, 23, &[bvec4, bool_ty, 4]);
    inst(&mut w, 21, &[u32_ty, 32, 0]);
    for (c, v) in [(c0, 0), (c1, 1), (c2, 2), (c3, 3)] {
        inst(&mut w, 43, &[u32_ty, c, v]);
    }
    inst(&mut w, 28, &[arr3, vec4, c3]);
    inst(&mut w, 32, &[ptr_in_arr, 1, arr3]);
    inst(&mut w, 32, &[ptr_in_v4, 1, vec4]);
    inst(&mut w, 32, &[ptr_out_v4, 3, vec4]);
    if let (Some(pu_in), Some(pu_out)) = (ptr_in_u32, ptr_out_u32) {
        inst(&mut w, 32, &[pu_in, 1, u32_ty]);
        inst(&mut w, 32, &[pu_out, 3, u32_ty]);
    }
    for &(_, i, o) in &attrs {
        inst(&mut w, 59, &[ptr_in_arr, i, 1]);
        inst(&mut w, 59, &[ptr_out_v4, o, 3]);
    }
    if let (Some(pu_in), Some(pu_out), Some(pi), Some(po)) =
        (ptr_in_u32, ptr_out_u32, prim_in, prim_out)
    {
        inst(&mut w, 59, &[pu_in, pi, 1]);
        inst(&mut w, 59, &[pu_out, po, 3]);
    }
    inst(&mut w, 54, &[void, main, 0, fn_ty]);
    inst(&mut w, 248, &[label]);
    w.extend_from_slice(&body);
    inst(&mut w, 253, &[]);
    inst(&mut w, 56, &[]);
    w[3] = next;
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_three_vertex_rect_into_two_triangles() {
        let v0 = [-1.0, 1.0, 0.0, 1.0];
        let v1 = [1.0, 1.0, 0.0, 1.0];
        let v2 = [-1.0, -1.0, 0.0, 1.0];
        let tris = expand_rect_list_positions(&[v0, v1, v2]);
        assert_eq!(tris.len(), 6);
        assert_eq!(tris[5], [1.0, -1.0, 0.0, 1.0]);
        assert_eq!(expanded_vertex_count(3), 6);
        assert_eq!(expand_rect_list_indices(1), vec![0, 1, 2, 2, 1, 3]);
    }

    #[test]
    fn rectlist_gs_validates_and_reads_vs_locations() {
        assert_eq!(RECTLIST_TOPOLOGY_ID, 17);
        assert_eq!(RECTLIST_VK_MARKER, -17);
        // A VS output interface: Position (builtin) + params at 0 and 3.
        let mut vs = vec![0x0723_0203, 0x0001_0600, 0, 10, 0];
        for (var, loc) in [(5u32, 0u32), (6, 3)] {
            vs.extend_from_slice(&[(4 << 16) | 71, var, 30, loc]);
        }
        for var in [4u32, 5, 6] {
            vs.extend_from_slice(&[(4 << 16) | 59, 2, var, 3]);
        }
        let locs = vs_param_locations(&vs);
        assert_eq!(locs, [0, 3]);
        let spv = emit_rectlist_gs_spirv_with_skip(&locs, false);
        crate::spirv_check::check(&spv).expect("spirv_check failed on rectlist GS (no skip)");
        let spv_skip = emit_rectlist_gs_spirv_with_skip(&locs, true);
        crate::spirv_check::check(&spv_skip).expect("spirv_check failed on rectlist GS (skip_nan)");
        let has_op = |words: &[u32], op: u16| {
            let mut i = 5;
            while i < words.len() {
                let len = (words[i] >> 16) as usize;
                if (words[i] & 0xffff) as u16 == op {
                    return true;
                }
                i += len.max(1);
            }
            false
        };
        assert!(!has_op(&spv, 156), "skip_nan=false should not emit OpIsNan");
        assert!(has_op(&spv_skip, 156), "skip_nan=true must emit OpIsNan");
        assert!(
            has_op(&spv_skip, 250),
            "skip_nan=true must emit OpBranchConditional"
        );
        let tmp = std::env::temp_dir().join("strata_test_rect_gs.spv");
        let bytes: Vec<u8> = spv_skip.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&tmp, &bytes).unwrap();
        if let Ok(out) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&tmp)
            .output()
        {
            assert!(
                out.status.success(),
                "spirv-val failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
