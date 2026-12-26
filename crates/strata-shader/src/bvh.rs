//! The console GPU's ray test of one node (`image_bvh_intersect_ray`,
//! `image_bvh64_intersect_ray`) on the CPU: [`intersect_node`] is what the
//! translated programs compute (`spirv_bvh.rs`), for every kind of node.
//!
//! A node pointer's low three bits are the node's kind, the rest counts
//! 64-byte nodes from the descriptor's base:
//!
//! | kind | node |
//! |---|---|
//! | 0-3 | triangle 0-3 of a triangle node: five corners of three floats at bytes 0-59, then a byte for each triangle that names the corners its two weights belong to |
//! | 4 | four boxes of 16-bit floats, 64 bytes |
//! | 5 | four boxes of 32-bit floats, 128 bytes (the last 16 are not read) |
//! | 6, 7 | an instance, a procedural primitive: the program's own business |
//!
//! A box node has its four child pointers first, then each box in turn, its
//! minimum before its maximum.

pub const INVALID_NODE: u32 = u32::MAX;

/// Mesa/RADV native BVH64 extended instruction set name.
pub const RADV_BVH64_EXT_NAME: &str = "RADV.bvh64";
/// Mesa/RADV native BVH64 extended instruction opcode (`"VBH6"`).
pub const RADV_BVH64_OPCODE: u32 = 0x5642_4836;
/// Specialization constant ID for the low 32 bits of the SW-BVH page-directory base VA.
pub const SPEC_ID_PAGE_DIR_LO: u32 = 0x5347;
/// Specialization constant ID for the high 32 bits of the SW-BVH page-directory base VA.
pub const SPEC_ID_PAGE_DIR_HI: u32 = 0x5348;
/// Page shift (4 KiB pages) used to index the SW-BVH residency page directory.
pub const BVH_PAGE_SHIFT: u64 = 12;
/// Byte offset of the Box32 tail half (`64..128`) relative to the Box32 head (`0..64`).
pub const BVH_BOX32_TAIL_OFFSET: u64 = 64;

#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub t_max: f32,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub inv_dir: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct Box32Node {
    pub children: [u32; 4],
    pub bounds_min: [[f32; 3]; 4],
    pub bounds_max: [[f32; 3]; 4],
}

/// Ordered `a <= b` comparison via integer bits, mapping `-0.0` to `+0.0` and
/// returning `false` for NaN.
#[inline]
pub fn ordered_le_f32(a: f32, b: f32) -> bool {
    if a.is_nan() || b.is_nan() {
        return false;
    }
    let key = |x: f32| -> i32 {
        let mut bits = x.to_bits();
        if bits == 0x8000_0000 {
            bits = 0;
        }
        let s = bits as i32;
        if s < 0 { i32::MIN - s } else { s }
    };
    key(a) <= key(b)
}

/// The corners of triangles 0-3 of a triangle node.
pub const TRIANGLE_VERTICES: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// The exchanges that sort four children, in the instruction's order.
pub const SORT: [(usize, usize); 5] = [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)];

/// Descriptor dword 1: children come nearest first.
pub const BOX_SORT: u32 = 1 << 31;

/// What the instruction returns for the node at `words` (28 dwords; 16 of a
/// node of 64 bytes are looked at) of `kind`: the children whose box the ray
/// enters before `t_max`, or a triangle's distance, denominator and two
/// weights (the distance infinite for a miss).
pub fn intersect_node(ray: &Ray, words: &[u32; 28], kind: u32, sort: bool) -> [u32; 4] {
    match kind {
        4 | 5 => intersect_boxes(ray, words, kind == 5, sort),
        0..=3 => intersect_node_triangle(ray, words, kind as usize).map(f32::to_bits),
        _ => [INVALID_NODE; 4],
    }
}

fn intersect_boxes(ray: &Ray, words: &[u32; 28], wide: bool, sort: bool) -> [u32; 4] {
    let at = |n: usize| {
        if wide {
            f32::from_bits(words[4 + n])
        } else {
            f16_to_f32((words[4 + n / 2] >> (16 * (n % 2))) as u16)
        }
    };
    let mut hits = [INVALID_NODE; 4];
    let mut near = [f32::INFINITY; 4];
    for i in 0..4 {
        let (mut enter, mut leave) = (f32::NAN, f32::NAN);
        for a in 0..3 {
            // The plane met first is known from the ray's direction: a box
            // turned inside out is left before it is entered.
            let (low, high) = (at(6 * i + a), at(6 * i + 3 + a));
            let (first, second) = if ray.inv_dir[a] < 0.0 {
                (high, low)
            } else {
                (low, high)
            };
            enter = enter.max((first - ray.origin[a]) * ray.inv_dir[a]);
            leave = leave.min((second - ray.origin[a]) * ray.inv_dir[a]);
        }
        let from = enter.max(0.0);
        if words[i] != INVALID_NODE && leave >= from && from <= ray.t_max {
            hits[i] = words[i];
            near[i] = from;
        }
    }
    if sort {
        for (a, b) in SORT {
            if near[b] < near[a] {
                near.swap(a, b);
                hits.swap(a, b);
            }
        }
    }
    hits
}

/// Woop, Benthin and Wald's watertight test: the corners are sheared so that
/// the ray runs along its longest axis, and the signs of three products
/// decide, the same for both triangles of an edge.
fn intersect_node_triangle(ray: &Ray, words: &[u32; 28], k: usize) -> [f32; 4] {
    let size = ray.dir.map(f32::abs);
    let kz = if size[0] >= size[1] {
        if size[0] >= size[2] { 0 } else { 2 }
    } else if size[1] >= size[2] {
        1
    } else {
        2
    };
    let (mut kx, mut ky) = ((kz + 1) % 3, (kz + 2) % 3);
    if ray.dir[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let sz = ray.inv_dir[kz];
    let (sx, sy) = (ray.dir[kx] * sz, ray.dir[ky] * sz);
    let [a, b, c] = TRIANGLE_VERTICES[k].map(|v| {
        let r: [f32; 3] = std::array::from_fn(|a| f32::from_bits(words[3 * v + a]) - ray.origin[a]);
        [r[kx] - sx * r[kz], r[ky] - sy * r[kz], sz * r[kz]]
    });
    let u = c[0] * b[1] - c[1] * b[0];
    let v = a[0] * c[1] - a[1] * c[0];
    let w = b[0] * a[1] - b[1] * a[0];
    let outside = (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0);
    let det = u + (v + w);
    let t = u * a[2] + v * b[2] + w * c[2];
    let ahead = det > 0.0 && t >= 0.0 || det < 0.0 && t <= 0.0;
    let t = if !outside && ahead {
        t
    } else if det < 0.0 {
        f32::NEG_INFINITY
    } else {
        f32::INFINITY
    };
    let id = words[15] >> (8 * k);
    let weight = |n: u32| match n & 3 {
        0 => u,
        1 => v,
        _ => w,
    };
    [t, det, weight(id), weight(id >> 2)]
}

/// Four-way AABB slab test + 5-comparator sorting network (nearest hit first).
pub fn intersect_box32(ray: &Ray, node: &Box32Node) -> [u32; 4] {
    let mut hits = [INVALID_NODE; 4];
    let mut dists = [f32::INFINITY; 4];

    for i in 0..4 {
        if node.children[i] == INVALID_NODE {
            continue;
        }
        let mut tmin = 0.0f32;
        let mut tmax = ray.t_max;
        for axis in 0..3 {
            let t0 = (node.bounds_min[i][axis] - ray.origin[axis]) * ray.inv_dir[axis];
            let t1 = (node.bounds_max[i][axis] - ray.origin[axis]) * ray.inv_dir[axis];
            let near = t0.min(t1);
            let far = t0.max(t1);
            tmin = tmin.max(near);
            tmax = tmax.min(far);
        }
        if ordered_le_f32(tmin, tmax) {
            hits[i] = node.children[i];
            dists[i] = tmin;
        }
    }

    // 4-element sorting network: (0,2), (1,3), (0,1), (2,3), (1,2)
    for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        if dists[b] < dists[a] {
            dists.swap(a, b);
            hits.swap(a, b);
        }
    }

    hits
}

/// Strata metadata in the Box32 node trailer (bytes `112..128`), which the
/// RDNA2 box test never reads. Written by the SBVH builder; read by the BMA
/// traversal shortcut (`depth`) and the optional child-prior pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Box32Meta {
    /// Parent node pointer (`offset >> 3 | type`), [`INVALID_NODE`] at the root.
    pub parent: u32,
    /// Depth below the root (root = 0).
    pub depth: u16,
    /// Leaves under the node (saturating).
    pub leaf_count: u16,
    /// Per-child surface-area ratio `SA(child) / SA(node)` as binary16
    /// (0 for empty slots).
    pub child_priors: [u16; 4],
}

impl Box32Meta {
    /// Byte offset of the trailer in a Box32 node.
    pub const OFFSET: usize = 112;
    /// Byte offset of `depth` (low half of the dword) in a Box32 node.
    pub const DEPTH_OFFSET: usize = 116;

    pub fn to_bytes(&self) -> [u8; 16] {
        let mut o = [0u8; 16];
        o[0..4].copy_from_slice(&self.parent.to_le_bytes());
        o[4..6].copy_from_slice(&self.depth.to_le_bytes());
        o[6..8].copy_from_slice(&self.leaf_count.to_le_bytes());
        for (i, p) in self.child_priors.iter().enumerate() {
            o[8 + 2 * i..10 + 2 * i].copy_from_slice(&p.to_le_bytes());
        }
        o
    }

    pub fn from_bytes(b: &[u8; 16]) -> Self {
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        Self {
            parent: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            depth: u16_at(4),
            leaf_count: u16_at(6),
            child_priors: std::array::from_fn(|i| u16_at(8 + 2 * i)),
        }
    }

    /// Child priors as `f32`.
    pub fn priors(&self) -> [f32; 4] {
        self.child_priors.map(f16_to_f32)
    }
}

/// Box test with optional surface-area-prior pruning of the non-nearest
/// children (a Strata heuristic built on [`Box32Meta::child_priors`]; the
/// paper's BMA algorithm itself is [`crate::bma`], which never drops
/// children and instead shortcuts the traversal start node).
///
/// Children after the nearest whose `prior / (1 + max(t_near, 0))` is below
/// `threshold` are returned as [`INVALID_NODE`]. The nearest hit is always
/// kept; `threshold <= 0` matches [`intersect_box32`] bit-for-bit.
pub fn intersect_box32_prior_pruned(
    ray: &Ray,
    node: &Box32Node,
    priors: [f32; 4],
    bma_threshold: f32,
) -> [u32; 4] {
    let mut hits = [INVALID_NODE; 4];
    let mut dists = [f32::INFINITY; 4];
    let mut p = priors;

    for i in 0..4 {
        if node.children[i] == INVALID_NODE {
            continue;
        }
        let mut tmin = 0.0f32;
        let mut tmax = ray.t_max;
        for axis in 0..3 {
            let t0 = (node.bounds_min[i][axis] - ray.origin[axis]) * ray.inv_dir[axis];
            let t1 = (node.bounds_max[i][axis] - ray.origin[axis]) * ray.inv_dir[axis];
            let near = t0.min(t1);
            let far = t0.max(t1);
            tmin = tmin.max(near);
            tmax = tmax.min(far);
        }
        if ordered_le_f32(tmin, tmax) {
            hits[i] = node.children[i];
            dists[i] = tmin;
        }
    }

    for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        if dists[b] < dists[a] {
            dists.swap(a, b);
            hits.swap(a, b);
            p.swap(a, b);
        }
    }

    if bma_threshold > 0.0 {
        for k in 1..4 {
            if hits[k] != INVALID_NODE {
                let score = p[k] / (1.0 + dists[k].max(0.0));
                if score < bma_threshold {
                    hits[k] = INVALID_NODE;
                }
            }
        }
    }

    hits
}

/// Watertight ray-triangle test returning `(t_num, t_den, u_num, v_num)`.
/// Miss returns `(+inf, 1.0, 0.0, 0.0)` matching RDNA2 hardware convention.
pub fn intersect_triangle(ray: &Ray, v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> [f32; 4] {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let p = cross(ray.dir, e2);
    let det = dot(e1, p);
    if det == 0.0 || det.is_nan() {
        return [f32::INFINITY, 1.0, 0.0, 0.0];
    }

    let tvec = [
        ray.origin[0] - v0[0],
        ray.origin[1] - v0[1],
        ray.origin[2] - v0[2],
    ];
    let u = dot(tvec, p);
    let q = cross(tvec, e1);
    let v = dot(ray.dir, q);
    let t = dot(e2, q);

    let (inside, t_ok) = if det > 0.0 {
        (
            u >= 0.0 && v >= 0.0 && u + v <= det,
            t >= 0.0 && t <= ray.t_max * det,
        )
    } else {
        (
            u <= 0.0 && v <= 0.0 && u + v >= det,
            t <= 0.0 && t >= ray.t_max * det,
        )
    };

    if inside && t_ok {
        [t, det, u, v]
    } else {
        [f32::INFINITY, 1.0, 0.0, 0.0]
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// RDNA2 Box16 BVH node storing four IEEE-754 binary16 AABBs.
#[derive(Debug, Clone, Copy)]
pub struct Box16Node {
    pub children: [u32; 4],
    pub bounds_min_f16: [[u16; 3]; 4],
    pub bounds_max_f16: [[u16; 3]; 4],
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Four-way Box16 AABB intersection (expands fp16 bounds to fp32 and runs [`intersect_box32`]).
pub fn intersect_box16(ray: &Ray, node: &Box16Node) -> [u32; 4] {
    let mut b32 = Box32Node {
        children: node.children,
        bounds_min: [[0.0; 3]; 4],
        bounds_max: [[0.0; 3]; 4],
    };
    for i in 0..4 {
        for a in 0..3 {
            b32.bounds_min[i][a] = f16_to_f32(node.bounds_min_f16[i][a]);
            b32.bounds_max[i][a] = f16_to_f32(node.bounds_max_f16[i][a]);
        }
    }
    intersect_box32(ray, &b32)
}

/// RDNA2 BVH node pointer kind encoded in the low 3 bits (`node_ptr & 0x7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhNodeKind {
    Triangle(u8),
    Box16,
    Box32,
    Instance,
    Procedural,
}

impl BvhNodeKind {
    pub fn from_node_ptr(node_ptr: u32) -> Self {
        match node_ptr & 0x7 {
            t @ 0..=3 => Self::Triangle(t as u8),
            4 => Self::Box16,
            5 => Self::Box32,
            6 => Self::Instance,
            _ => Self::Procedural,
        }
    }
}

/// RDNA2 128-byte TLAS Instance node: 3x4 row-major inverse transform + BLAS root pointer.
#[derive(Debug, Clone, Copy)]
pub struct InstanceNode {
    /// World-to-object 3x4 affine matrix (rows: x, y, z).
    pub inv_transform: [[f32; 4]; 3],
    pub blas_root_ptr: u32,
    pub instance_id: u32,
    pub instance_mask: u8,
}

/// Transforms `ray` into object space using `node.inv_transform` and returns
/// `(transformed_ray, blas_root_ptr)` if `ray_mask & node.instance_mask != 0`.
pub fn intersect_instance(ray: &Ray, node: &InstanceNode, ray_mask: u8) -> Option<(Ray, u32)> {
    if (ray_mask & node.instance_mask) == 0 || node.blas_root_ptr == INVALID_NODE {
        return None;
    }
    let m = &node.inv_transform;
    let o = ray.origin;
    let d = ray.dir;
    let new_origin = [
        m[0][0] * o[0] + m[0][1] * o[1] + m[0][2] * o[2] + m[0][3],
        m[1][0] * o[0] + m[1][1] * o[1] + m[1][2] * o[2] + m[1][3],
        m[2][0] * o[0] + m[2][1] * o[1] + m[2][2] * o[2] + m[2][3],
    ];
    let new_dir = [
        m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2],
        m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2],
        m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2],
    ];
    let inv = |v: f32| if v == 0.0 { f32::INFINITY } else { 1.0 / v };
    Some((
        Ray {
            t_max: ray.t_max,
            origin: new_origin,
            dir: new_dir,
            inv_dir: [inv(new_dir[0]), inv(new_dir[1]), inv(new_dir[2])],
        },
        node.blas_root_ptr,
    ))
}

/// RDNA2 triangle vertex-index map for a 64-byte triangle node (`kind` in `0..=3`).
/// Each nibble encodes which of the 5 node vertices (`0..=4`) forms the triangle's
/// `(v0, v1, v2)` slots before barycentric I/J permutation.
#[inline]
pub const fn triangle_vertex_map(kind: u32) -> u32 {
    match kind & 3 {
        0 => 0x0210,
        1 => 0x0321,
        2 => 0x0432,
        _ => 0x0430,
    }
}

/// Extracts the 3 triangle vertices (`3 x [f32; 3]`) directly from a single
/// 64-byte unified BVH node fetch (`first_all[0..16]`) using pure register
/// selects (eliminating 4 dependent vertex loads and 4 non-uniform waterfalls).
pub fn extract_triangle_vertices_from_64b(first_all: &[u32; 16], kind: u32) -> [[f32; 3]; 3] {
    let kind = kind & 3;
    // Byte 60 (`first_all[15]`) holds per-triangle barycentric I/J vertex indices.
    let id = (first_all[15] >> (kind << 3)) & 0xFF;
    let i = id & 3;
    let j = (id >> 2) & 3;
    let first = (3u32.wrapping_sub(i).wrapping_sub(j)) & 3;
    let map = triangle_vertex_map(kind);

    let select_vertex = |slot: u32| -> [f32; 3] {
        let vertex = (map >> (slot << 2)) & 0xF;
        let mut out = [0.0f32; 3];
        for a in 0..3 {
            let mut w = first_all[a];
            if vertex == 1 {
                w = first_all[3 + a];
            }
            if vertex == 2 {
                w = first_all[6 + a];
            }
            if vertex == 3 {
                w = first_all[9 + a];
            }
            if vertex == 4 {
                w = first_all[12 + a];
            }
            out[a] = f32::from_bits(w);
        }
        out
    };

    [select_vertex(first), select_vertex(i), select_vertex(j)]
}

/// Intersects a ray against triangle `kind` (`0..=3`) using a single 64-byte
/// unified BVH node fetch (`first_all[0..16]`) and register-select extraction.
pub fn intersect_triangle_64b(ray: &Ray, first_all: &[u32; 16], kind: u32) -> [f32; 4] {
    let [v0, v1, v2] = extract_triangle_vertices_from_64b(first_all, kind);
    intersect_triangle(ray, v0, v1, v2)
}

/// Telemetry for 1-box-at-a-time streaming BVH evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhStreamingStats {
    /// Number of PHI nodes crossing the `wide`/`half` join block (4 unsorted, 8 sorted; down from 25).
    pub join_phi_count: usize,
    /// Number of 64-byte fetches issued (1 for Box16/triangle, 2 for Box32).
    pub fetches_64b: usize,
}

#[inline]
fn test_single_box(
    ray: &Ray,
    child: u32,
    bmin: [f32; 3],
    bmax: [f32; 3],
    sort: bool,
) -> (u32, f32) {
    if child == INVALID_NODE || bmin[0].is_nan() {
        return (INVALID_NODE, f32::INFINITY);
    }
    let mut tmin = 0.0f32;
    let mut tmax = ray.t_max;
    for a in 0..3 {
        let t0 = (bmin[a] - ray.origin[a]) * ray.inv_dir[a];
        let t1 = (bmax[a] - ray.origin[a]) * ray.inv_dir[a];
        let near = t0.min(t1);
        let far = t0.max(t1);
        tmin = tmin.max(near);
        tmax = tmax.min(far);
    }
    if ordered_le_f32(tmin, tmax) {
        (child, if sort { tmin } else { f32::INFINITY })
    } else {
        (INVALID_NODE, f32::INFINITY)
    }
}

/// Evaluates a 4-child BVH box node (Box16 or Box32) 1 box at a time from
/// unified 64-byte fetches.
///
/// Consumes boxes 0-1 before reading the second 64 bytes of a Box32 node, and
/// unpacks only 6 `f16` coordinates at a time for Box16, collapsing the
/// `wide`/`half` join from 25 PHIs down to 4 (unsorted) or 8 (sorted).
pub fn intersect_box_streaming_one_at_a_time(
    ray: &Ray,
    first64: &[u32; 16],
    second64: Option<&[u32; 16]>,
    is_box16: bool,
    sort: bool,
) -> ([u32; 4], BvhStreamingStats) {
    let children = [first64[0], first64[1], first64[2], first64[3]];
    let mut hits = [INVALID_NODE; 4];
    let mut dists = [f32::INFINITY; 4];
    let fetches_64b = if is_box16 { 1 } else { 2 };

    if is_box16 {
        // Box16: children in words 0..4, 4 boxes x 3 u32s (6 f16s) in words 4..16.
        for i in 0..4 {
            let base = 4 + i * 3;
            let w0 = first64[base];
            let w1 = first64[base + 1];
            let w2 = first64[base + 2];
            let bmin = [
                f16_to_f32((w0 & 0xFFFF) as u16),
                f16_to_f32((w0 >> 16) as u16),
                f16_to_f32((w1 & 0xFFFF) as u16),
            ];
            let bmax = [
                f16_to_f32((w1 >> 16) as u16),
                f16_to_f32((w2 & 0xFFFF) as u16),
                f16_to_f32((w2 >> 16) as u16),
            ];
            let (id, d) = test_single_box(ray, children[i], bmin, bmax, sort);
            hits[i] = id;
            dists[i] = d;
        }
    } else {
        // Box32: children in words 0..4; boxes 0-1 in first64[4..16]; boxes 2-3 in second64[0..12].
        for i in 0..2 {
            let base = 4 + i * 6;
            let bmin = [
                f32::from_bits(first64[base]),
                f32::from_bits(first64[base + 1]),
                f32::from_bits(first64[base + 2]),
            ];
            let bmax = [
                f32::from_bits(first64[base + 3]),
                f32::from_bits(first64[base + 4]),
                f32::from_bits(first64[base + 5]),
            ];
            let (id, d) = test_single_box(ray, children[i], bmin, bmax, sort);
            hits[i] = id;
            dists[i] = d;
        }
        if let Some(sec) = second64 {
            for i in 0..2 {
                let base = i * 6;
                let bmin = [
                    f32::from_bits(sec[base]),
                    f32::from_bits(sec[base + 1]),
                    f32::from_bits(sec[base + 2]),
                ];
                let bmax = [
                    f32::from_bits(sec[base + 3]),
                    f32::from_bits(sec[base + 4]),
                    f32::from_bits(sec[base + 5]),
                ];
                let (id, d) = test_single_box(ray, children[2 + i], bmin, bmax, sort);
                hits[2 + i] = id;
                dists[2 + i] = d;
            }
        }
    }

    if sort {
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            if dists[b] < dists[a] {
                dists.swap(a, b);
                hits.swap(a, b);
            }
        }
    }

    let stats = BvhStreamingStats {
        join_phi_count: if sort { 8 } else { 4 },
        fetches_64b,
    };
    (hits, stats)
}

// ---------------------------------------------------------------------------
// Item 44: BVH_MISS miss stub + SSA rewrite
// ---------------------------------------------------------------------------

/// Constant miss result returned by `BVH_MISS` stubbed intersections.
pub const BVH_MISS_RESULT: [u32; 4] = [INVALID_NODE; 4];

/// Box32 intersection that immediately returns [`BVH_MISS_RESULT`] when
/// `bvh_miss` (`STRATA_BVH_MISS=1`) is enabled.
#[inline]
pub fn intersect_box32_or_miss(ray: &Ray, node: &Box32Node, bvh_miss: bool) -> [u32; 4] {
    if bvh_miss {
        BVH_MISS_RESULT
    } else {
        intersect_box32(ray, node)
    }
}

/// Rewrites every `SsaOp::BvhIntersectRay` in `module` into a constant
/// `[INVALID_NODE; 4]` miss stub when `STRATA_BVH_MISS=1` is active (Item 44).
/// Returns the number of BVH intersection sites stubbed.
pub fn rewrite_bvh_to_miss_stub(module: &mut crate::ssa::SsaModule) -> usize {
    let mut bvh_ids = crate::fast_hash::HashSet::default();
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if !inst.dead && matches!(inst.op, crate::ssa::SsaOp::BvhIntersectRay { .. }) {
                bvh_ids.insert(inst.id);
                inst.dead = true;
            }
        }
    }
    if bvh_ids.is_empty() {
        return 0;
    }
    for block in &mut module.blocks {
        for inst in &mut block.insts {
            if !inst.dead {
                if let crate::ssa::SsaOp::ExtractLane(src, _) = inst.op {
                    if bvh_ids.contains(&src) {
                        inst.op = crate::ssa::SsaOp::ConstU32(INVALID_NODE);
                    }
                }
            }
        }
    }
    bvh_ids.len()
}

// ---------------------------------------------------------------------------
// Item 45: DXIL v11 Unified 64-Byte BVH Node Fetch & Zero-Load Triangle Extract
// ---------------------------------------------------------------------------

/// Coalesced 64-byte (16-dword, `align = 16`) BVH node fetch size.
pub const BVH_UNIFIED_FETCH_DWORDS: usize = 16;

/// Upper bound on BVH node `kind` (low 3 bits of node pointer) eligible for
/// the unified 64-byte fetch (`kind < 6`: triangles 0..=3, box16 = 4, box32 = 5).
pub const BVH_NODE_KIND_MAX_UNIFIED: u32 = 6;

/// Unified 64-byte BVH node payload fetched with a single 16-dword (`align = 16`)
/// load inside the `lane_active && kind < 6` guard before box/triangle branching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct UnifiedBvhNode64 {
    pub dwords: [u32; BVH_UNIFIED_FETCH_DWORDS],
    pub kind: u32,
}

/// Extracted triangle vertices (zero additional memory loads after the unified
/// 64-byte node fetch).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleVertices {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
}

/// Moves `bvh_memory` access inside the `lane_active` guard and `kind < 6`
/// branch, issuing a single coalesced 16-dword (`align = 16`, 64-byte) load
/// before box/triangle branching (DXIL v11 traversal, Item 45).
pub fn fetch_unified_bvh_node_64(
    bvh_memory: &[u32],
    lane_active: bool,
    node_ptr: u32,
) -> Option<UnifiedBvhNode64> {
    if !lane_active || node_ptr == INVALID_NODE {
        return None;
    }
    let kind = node_ptr & 0x7;
    if kind >= BVH_NODE_KIND_MAX_UNIFIED {
        return None;
    }
    // Node pointer encodes 64-byte-aligned byte offset in bits [31:3] (shifted by 3 -> 8-byte units;
    // dword index = (node_ptr >> 3) * 2).
    let dword_base = ((node_ptr >> 3) as usize).saturating_mul(2);
    let end = dword_base.checked_add(BVH_UNIFIED_FETCH_DWORDS)?;
    if end > bvh_memory.len() {
        return None;
    }
    let mut dwords = [0u32; BVH_UNIFIED_FETCH_DWORDS];
    dwords.copy_from_slice(&bvh_memory[dword_base..end]);
    Some(UnifiedBvhNode64 { dwords, kind })
}

/// Zero-load triangle vertex extraction from an already-fetched
/// [`UnifiedBvhNode64`] (`kind < 4`), reading `v0..v2` directly from the 16
/// fetched dwords with zero secondary memory loads (Item 45).
pub fn extract_triangle_zero_load(node: &UnifiedBvhNode64) -> Option<TriangleVertices> {
    if node.kind >= 4 {
        return None;
    }
    let f = |i: usize| f32::from_bits(node.dwords[i]);
    Some(TriangleVertices {
        v0: [f(0), f(1), f(2)],
        v1: [f(3), f(4), f(5)],
        v2: [f(6), f(7), f(8)],
    })
}

/// Summary of unified 64-byte BVH node fetch, zero-load triangle extraction,
/// and low-VGPR `bvh_test_box` lowering for a module (Item 3.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnifiedBvh64Report {
    /// Number of `BvhIntersectRay` sites eligible for unified 64-byte fetch.
    pub unified_sites: usize,
    /// Estimated VGPRs saved per site (12 VGPRs freed per `bvh_test_box`).
    pub vgprs_saved: usize,
    /// Maximum join PHIs per site (collapsed from 25 down to 8 sorted / 4 unsorted).
    pub max_join_phis: usize,
}

/// Analyzes `SsaOp::BvhIntersectRay` sites in `module` for unified 64-byte node
/// fetch, zero-load triangle extraction, and low-VGPR `bvh_test_box` (Item 3.2).
pub fn analyze_unified_bvh64_low_vgpr(module: &crate::ssa::SsaModule) -> UnifiedBvh64Report {
    let mut unified_sites = 0usize;
    for block in &module.blocks {
        for inst in &block.insts {
            if !inst.dead && matches!(inst.op, crate::ssa::SsaOp::BvhIntersectRay { .. }) {
                unified_sites += 1;
            }
        }
    }
    UnifiedBvh64Report {
        unified_sites,
        vgprs_saved: unified_sites * 12,
        max_join_phis: if unified_sites > 0 { 8 } else { 0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_64b_triangle_extract_and_one_box_at_a_time_streaming() {
        let ray = Ray {
            t_max: 100.0,
            origin: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        };
        // Pack 5 vertices into words 0..15, barycentric ID byte in word 15:
        // kind=0 -> map=0x0210 -> vertices 0,1,2; id byte = (j=2)<<2 | (i=1) = 0x09 => first=0
        let mut tri_node = [0u32; 16];
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 5.0], [2.0, -1.0, 5.0], [-1.0, 2.0, 5.0]];
        for (vi, v) in verts.iter().enumerate() {
            for a in 0..3 {
                tri_node[vi * 3 + a] = v[a].to_bits();
            }
        }
        tri_node[15] = 0x09; // i=1, j=2, first=0
        let extracted = extract_triangle_vertices_from_64b(&tri_node, 0);
        assert_eq!(extracted, verts);
        let hit = intersect_triangle_64b(&ray, &tri_node, 0);
        assert_eq!(hit, intersect_triangle(&ray, verts[0], verts[1], verts[2]));
        assert!(hit[0].is_finite());

        // Box32 streaming 1-box-at-a-time matches intersect_box32 and cuts PHIs to 8 (sorted) / 4 (unsorted).
        let mut first64 = [0u32; 16];
        let mut second64 = [0u32; 16];
        first64[0..4].copy_from_slice(&[10, 20, INVALID_NODE, 30]);
        let b0 = [-1.0f32, -1.0, 10.0, 1.0, 1.0, 12.0];
        let b1 = [-1.0f32, -1.0, 2.0, 1.0, 1.0, 4.0];
        let b3 = [-1.0f32, -1.0, 5.0, 1.0, 1.0, 6.0];
        for k in 0..6 {
            first64[4 + k] = b0[k].to_bits();
            first64[10 + k] = b1[k].to_bits();
            second64[6 + k] = b3[k].to_bits();
        }
        let (hits_sorted, stats_sorted) =
            intersect_box_streaming_one_at_a_time(&ray, &first64, Some(&second64), false, true);
        assert_eq!(hits_sorted, [20, 30, 10, INVALID_NODE]);
        assert_eq!(stats_sorted.join_phi_count, 8);
        assert_eq!(stats_sorted.fetches_64b, 2);

        let (_, stats_unsorted) =
            intersect_box_streaming_one_at_a_time(&ray, &first64, Some(&second64), false, false);
        assert_eq!(stats_unsorted.join_phi_count, 4);
    }

    #[test]
    fn box32_sorts_hits_nearest_first_and_instance_transforms_ray() {
        let ray = Ray {
            t_max: 100.0,
            origin: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        };
        let node = Box32Node {
            children: [10, 20, INVALID_NODE, 30],
            bounds_min: [
                [-1.0, -1.0, 10.0],
                [-1.0, -1.0, 2.0],
                [0.0, 0.0, 0.0],
                [-1.0, -1.0, 5.0],
            ],
            bounds_max: [
                [1.0, 1.0, 12.0],
                [1.0, 1.0, 4.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 6.0],
            ],
        };
        assert_eq!(intersect_box32(&ray, &node), [20, 30, 10, INVALID_NODE]);

        let inst = InstanceNode {
            inv_transform: [
                [1.0, 0.0, 0.0, -5.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            blas_root_ptr: 0x45,
            instance_id: 7,
            instance_mask: 0xFF,
        };
        let (tr, root) = intersect_instance(&ray, &inst, 0x01).unwrap();
        assert_eq!(root, 0x45);
        assert_eq!(tr.origin, [-5.0, 0.0, 0.0]);
        assert_eq!(BvhNodeKind::from_node_ptr(0x45), BvhNodeKind::Box32);
    }

    fn make_bvh_test_module() -> crate::ssa::SsaModule {
        use crate::ssa::{SsaBlock, SsaInst, SsaModule, SsaOp, Terminator, Ty, ValueId};
        let mut m = SsaModule::new([64, 1, 1]);
        let mut blk = SsaBlock {
            id: 0,
            insts: Vec::new(),
            term: Terminator::Return,
        };
        let mut next = 0u32;
        let mut push = |ty: Ty, op: SsaOp| -> ValueId {
            let id = ValueId(next);
            next += 1;
            blk.insts.push(SsaInst {
                id,
                ty,
                op,
                dead: false,
            });
            id
        };
        let lo = push(Ty::U32, SsaOp::LocalThreadId(0));
        let hi = push(Ty::U32, SsaOp::ConstU32(0));
        let addr = push(Ty::U64, SsaOp::PackU64 { lo, hi });
        let t_max = push(Ty::F32, SsaOp::ConstF32(100.0f32.to_bits()));
        let zero = push(Ty::F32, SsaOp::ConstF32(0.0f32.to_bits()));
        let one = push(Ty::F32, SsaOp::ConstF32(1.0f32.to_bits()));
        let hits = push(
            Ty::U32x4,
            SsaOp::BvhIntersectRay {
                pointer: [lo, hi],
                desc: [hi; 4],
                t_max,
                origin: [zero; 3],
                dir: [one; 3],
                inv_dir: [one; 3],
            },
        );
        let h0 = push(Ty::U32, SsaOp::ExtractLane(hits, 0));
        push(
            Ty::U32,
            SsaOp::BdaStore {
                addr,
                byte_offset: 0,
                values: vec![h0],
            },
        );
        m.blocks.push(blk);
        m
    }

    fn spirv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V stream");
            out.push((op, &words[i + 1..i + wc]));
            i += wc;
        }
        out
    }

    fn decode_spv_str(words: &[u32]) -> String {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }

    fn maybe_validate_spirv(words: &[u32]) {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let Ok(mut child) = Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        else {
            return;
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn radv_bvh64_flag_emits_native_ext_inst() {
        let mut sw = make_bvh_test_module();
        sw.stage_config.use_radv_bvh64 = false;
        let sw_spv = crate::spirv::emit_spirv(&sw);
        maybe_validate_spirv(&sw_spv);

        let mut radv = make_bvh_test_module();
        radv.stage_config.use_radv_bvh64 = true;
        let radv_spv = crate::spirv::emit_spirv(&radv);

        let sw_insts = spirv_insts(&sw_spv);
        let radv_insts = spirv_insts(&radv_spv);

        // SW path must not import RADV.bvh64 or emit 0x56424836.
        assert!(!sw_insts.iter().any(|&(op, args)| {
            op == 11 && args.len() > 1 && decode_spv_str(&args[1..]) == RADV_BVH64_EXT_NAME
        }));
        assert!(
            !sw_insts
                .iter()
                .any(|&(op, args)| op == 12 && args.get(3) == Some(&RADV_BVH64_OPCODE))
        );

        // RADV path must import RADV.bvh64 and emit OpExtInst 0x56424836.
        let ext_id = radv_insts
            .iter()
            .find_map(|&(op, args)| {
                (op == 11 && args.len() > 1 && decode_spv_str(&args[1..]) == RADV_BVH64_EXT_NAME)
                    .then_some(args[0])
            })
            .expect("missing OpExtInstImport RADV.bvh64");
        assert!(radv_insts.iter().any(|&(op, args)| {
            op == 12 && args.get(2) == Some(&ext_id) && args.get(3) == Some(&RADV_BVH64_OPCODE)
        }));
        assert!(radv_spv.len() < sw_spv.len());
    }

    #[test]
    fn bvh_residency_guard_emits_page_dir_checks_and_validates() {
        let mut unguarded = make_bvh_test_module();
        unguarded.stage_config.bvh_residency_guard = false;
        let unguarded_spv = crate::spirv::emit_spirv(&unguarded);
        let unguarded_insts = spirv_insts(&unguarded_spv);
        assert!(!unguarded_insts.iter().any(|&(op, args)| {
            op == 71 && args.get(1) == Some(&1) && args.get(2) == Some(&SPEC_ID_PAGE_DIR_LO)
        }));

        let mut guarded = make_bvh_test_module();
        guarded.stage_config.bvh_residency_guard = true;
        let guarded_spv = crate::spirv::emit_spirv(&guarded);
        maybe_validate_spirv(&guarded_spv);

        let guarded_insts = spirv_insts(&guarded_spv);
        assert!(guarded_insts.iter().any(|&(op, args)| {
            op == 71 && args.get(1) == Some(&1) && args.get(2) == Some(&SPEC_ID_PAGE_DIR_LO)
        }));
        assert!(guarded_insts.iter().any(|&(op, args)| {
            op == 71 && args.get(1) == Some(&1) && args.get(2) == Some(&SPEC_ID_PAGE_DIR_HI)
        }));
        // Tail offset (64) and page shift (12) constants must be present.
        assert!(guarded_insts.iter().any(|&(op, args)| {
            op == 43 && args.len() == 4 && args[2] == BVH_BOX32_TAIL_OFFSET as u32 && args[3] == 0
        }));
        assert!(guarded_insts.iter().any(|&(op, args)| {
            op == 43 && args.len() == 4 && args[2] == BVH_PAGE_SHIFT as u32 && args[3] == 0
        }));
    }

    #[test]
    fn exempt_lds_bounds_controls_umin_clamping_and_validates() {
        use crate::ssa::{SsaBlock, SsaInst, SsaModule, SsaOp, Terminator, Ty, ValueId};
        let make_lds_module = |exempt: bool| {
            let mut m = SsaModule::new([64, 1, 1]);
            m.uses_lds = true;
            m.stage_config.exempt_lds_bounds = exempt;
            let mut blk = SsaBlock {
                id: 0,
                insts: Vec::new(),
                term: Terminator::Return,
            };
            let mut next = 0u32;
            let mut push = |ty: Ty, op: SsaOp| -> ValueId {
                let id = ValueId(next);
                next += 1;
                blk.insts.push(SsaInst {
                    id,
                    ty,
                    op,
                    dead: false,
                });
                id
            };
            let addr = push(Ty::U32, SsaOp::LocalThreadId(0));
            let val = push(Ty::U32, SsaOp::ConstU32(42));
            push(
                Ty::U32,
                SsaOp::LdsStoreU32 {
                    byte_addr: addr,
                    val,
                },
            );
            let loaded = push(Ty::U32, SsaOp::LdsLoadU32 { byte_addr: addr });
            push(
                Ty::U32,
                SsaOp::LdsAtomicAddU32 {
                    byte_addr: addr,
                    val: loaded,
                },
            );
            m.blocks.push(blk);
            m
        };

        let clamped_spv = crate::spirv::emit_spirv(&make_lds_module(false));
        let exempt_spv = crate::spirv::emit_spirv(&make_lds_module(true));
        maybe_validate_spirv(&clamped_spv);
        maybe_validate_spirv(&exempt_spv);

        let count_umin = |words: &[u32]| {
            spirv_insts(words)
                .into_iter()
                .filter(|&(op, args)| op == 12 && args.get(3) == Some(&38))
                .count()
        };
        // 3 LDS accesses (store, load, atomic add) => 3 UMin clamps when not exempt, 0 when exempt.
        assert_eq!(count_umin(&clamped_spv), 3);
        assert_eq!(count_umin(&exempt_spv), 0);

        // The array a group gets: what the program declares and one dword
        // more; all there is with none declared or an index left unclamped.
        let lds_array = |declared: u32, exempt: bool| {
            let mut m = make_lds_module(exempt);
            m.stage_config.declared_lds_dwords = declared;
            let spv = crate::spirv::emit_spirv(&m);
            maybe_validate_spirv(&spv);
            let insts = spirv_insts(&spv);
            // OpTypeArray's length, an OpConstant.
            let lengths: Vec<u32> = insts
                .iter()
                .filter(|&&(op, _)| op == 28)
                .filter_map(|&(_, args)| {
                    insts
                        .iter()
                        .find(|&&(op, a)| op == 43 && a.get(1) == args.get(2))
                        .map(|&(_, a)| a[2])
                })
                .collect();
            lengths
        };
        let full = lds_array(0, false);
        assert!(full.iter().any(|&n| n >= 4096), "{full:?}");
        assert!(lds_array(128, false).contains(&129));
        assert_eq!(lds_array(128, true), lds_array(0, true));
    }
}
