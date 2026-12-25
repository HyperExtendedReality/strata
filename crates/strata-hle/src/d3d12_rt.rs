//! `BuildRaytracingAccelerationStructure`: bounding volume hierarchies built
//! into title memory, in the node layout Strata's translated
//! `image_bvh64_intersect_ray` reads (No-API: an acceleration structure is
//! plain GPU memory the title's own traversal code walks). The opaque
//! triangle query helper can build Vulkan objects from a snapshot of that
//! memory for hardware closest-hit queries.
//!
//! Layout (Strata's model, offsets from the structure's base):
//!
//! | at | what |
//! | --- | --- |
//! | 0 | header: `'SBVH'`, version, used bytes (u64), node count, root pointer, kind, primitive count, root bounds (min xyz, max xyz) — 64 bytes |
//! | 64.. | 4-wide box nodes, 128 bytes: child pointers `[u32; 4]`, child `i`'s min at `16 + 12i`, max at `64 + 12i` (the offsets the SPIR-V lowering loads), 16 bytes padding |
//! | .. | leaves: triangles (64 bytes: three vertices, geometry index, primitive index, flags), AABBs (64 bytes: min, max, geometry, primitive), instances (128 bytes: bottom level address, world-to-object and object-to-world 3x4, ID/mask, contribution/flags) |
//!
//! Child pointers follow the RDNA2 convention of a node pointer: the byte
//! offset from the base divided by 8, with the node type in the low three
//! bits (0 triangle, 5 box, 6 instance, 7 procedural); `u32::MAX` is empty.
//! The translated intersection instruction takes absolute node addresses,
//! so traversal code adds the base back (`base + (ptr & !7) * 8`).

use strata_gpu::thin_list::{AccelBuild, AccelGeometry};

pub const MAGIC: u32 = u32::from_le_bytes(*b"SBVH");
pub const HEADER_BYTES: u64 = 64;
/// Box nodes use 112 bytes and pad to 128: node pointers (`address >> 3`
/// with the type in the low 3 bits) need 64-byte-aligned nodes.
pub const BOX_BYTES: u64 = 128;
pub const TRIANGLE_BYTES: u64 = 64;
pub const AABB_BYTES: u64 = 64;
pub const INSTANCE_BYTES: u64 = 128;
pub const TYPE_TRIANGLE: u32 = 0;
pub const TYPE_BOX: u32 = 5;
pub const TYPE_INSTANCE: u32 = 6;
pub const TYPE_PROCEDURAL: u32 = 7;
pub const INVALID: u32 = u32::MAX;

/// Valid D3D12 raytracing acceleration structure build flags (`0x3F`).
pub const VALID_BUILD_FLAGS_MASK: u32 = 0x3F;
/// Valid D3D12 raytracing geometry flags (`0x3`).
pub const VALID_GEOMETRY_FLAGS_MASK: u32 = 0x3;
/// Valid D3D12 raytracing instance flags (`0x0F`); strips console-only bits like `0xC0`.
pub const VALID_INSTANCE_FLAGS_MASK: u8 = 0x0F;
/// Mask for `D3D12_RAYTRACING_INSTANCE_DESC` dword 13 (`Contribution[23:0] | Flags[31:24]`):
/// preserves the 24-bit hit-group contribution and the 4 valid D3D12 instance flag bits.
pub const INSTANCE_CONTRIB_FLAGS_MASK: u32 = 0x0FFF_FFFF;

/// Sanitizes console acceleration-structure build flags to valid D3D12 bits (`0x3F`).
pub const fn sanitize_build_flags(flags: u32) -> u32 {
    flags & VALID_BUILD_FLAGS_MASK
}

/// Sanitizes console raytracing geometry flags to valid D3D12 bits (`0x3`).
pub const fn sanitize_geometry_flags(flags: u32) -> u32 {
    flags & VALID_GEOMETRY_FLAGS_MASK
}

/// Sanitizes console TLAS instance flags to valid D3D12 bits (`0x0F`), stripping
/// invalid console bits such as `0xC0`.
pub const fn sanitize_instance_flags(flags: u8) -> u8 {
    flags & VALID_INSTANCE_FLAGS_MASK
}

/// Sanitizes the packed `InstanceContributionToHitGroupIndex[23:0] | Flags[31:24]`
/// word in a `D3D12_RAYTRACING_INSTANCE_DESC`.
pub const fn sanitize_instance_contrib_flags(contrib_flags: u32) -> u32 {
    contrib_flags & INSTANCE_CONTRIB_FLAGS_MASK
}

/// Byte offset of the build generation in the header (the root box node is at
/// [`HEADER_BYTES`], so this is `root - 8`).
pub const BUILD_ID_OFFSET: u64 = HEADER_BYTES - strata_shader::bma::BUILD_ID_BEFORE_ROOT;

fn next_build_id() -> u32 {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    loop {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// Title memory access for the builder (by GPU address).
pub struct Memory<'a> {
    pub read: Box<dyn Fn(u64, usize) -> Option<Vec<u8>> + 'a>,
    pub write: Box<dyn Fn(u64, &[u8]) -> bool + 'a>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    const EMPTY: Aabb = Aabb {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };
    fn grow(&mut self, p: [f32; 3]) {
        for a in 0..3 {
            self.min[a] = self.min[a].min(p[a]);
            self.max[a] = self.max[a].max(p[a]);
        }
    }
    fn union(mut self, o: &Aabb) -> Aabb {
        self.grow(o.min);
        self.grow(o.max);
        self
    }
    fn centroid(&self) -> [f32; 3] {
        std::array::from_fn(|a| 0.5 * (self.min[a] + self.max[a]))
    }
    fn surface_area(&self) -> f32 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        2.0 * (dx * dy + dy * dz + dz * dx)
    }
}

/// A leaf to place: its bounds and the bytes of its node.
struct Leaf {
    bounds: Aabb,
    kind: u32,
    bytes: Vec<u8>,
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn half(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => s * f32::INFINITY,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

/// Reads vertex `i` in `format` at `va + i * stride`.
fn vertex(mem: &Memory<'_>, va: u64, stride: u64, format: u32, i: u64) -> Option<[f32; 3]> {
    let at = va + i * stride;
    Some(match format {
        16 => {
            let f = f32s(&(mem.read)(at, 8)?);
            [f[0], f[1], 0.0]
        }
        10 | 34 => {
            let b = (mem.read)(at, if format == 10 { 6 } else { 4 })?;
            let h: Vec<f32> = b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half(u16::from_le_bytes(*c)))
                .collect();
            [h[0], h[1], h.get(2).copied().unwrap_or(0.0)]
        }
        _ => {
            let f = f32s(&(mem.read)(at, 12)?);
            [f[0], f[1], f[2]]
        }
    })
}

fn transform(m: &[f32], p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| {
        m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]
    })
}

/// The inverse of a 3x4 affine transform (row-major).
fn invert(m: &[f32]) -> [f32; 12] {
    let a = |r: usize, c: usize| m[4 * r + c];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
        - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    let inv_det = if det.abs() > f32::MIN_POSITIVE {
        1.0 / det
    } else {
        0.0
    };
    let mut r = [[0f32; 3]; 3];
    r[0][0] = (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) * inv_det;
    r[0][1] = (a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2)) * inv_det;
    r[0][2] = (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)) * inv_det;
    r[1][0] = (a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2)) * inv_det;
    r[1][1] = (a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0)) * inv_det;
    r[1][2] = (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)) * inv_det;
    r[2][0] = (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0)) * inv_det;
    r[2][1] = (a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)) * inv_det;
    r[2][2] = (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)) * inv_det;
    let t = [a(0, 3), a(1, 3), a(2, 3)];
    let mut out = [0f32; 12];
    for row in 0..3 {
        for c in 0..3 {
            out[4 * row + c] = r[row][c];
        }
        out[4 * row + 3] = -(r[row][0] * t[0] + r[row][1] * t[1] + r[row][2] * t[2]);
    }
    out
}

fn leaves_of_geometry(
    mem: &Memory<'_>,
    g: &AccelGeometry,
    geom_index: u32,
    out: &mut Vec<Leaf>,
) -> Result<(), String> {
    match *g {
        AccelGeometry::Triangles {
            transform: xf,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_va,
            vertex_va,
            vertex_stride,
            opaque,
        } => {
            let m = if xf != 0 {
                Some(f32s(&(mem.read)(xf, 48).ok_or("transform unreadable")?))
            } else {
                None
            };
            let tris = if index_format == 0 {
                vertex_count / 3
            } else {
                index_count / 3
            };
            let index_bytes = match index_format {
                0 => 0,
                57 => 2,
                _ => 4,
            };
            let indices = if index_bytes > 0 {
                Some(
                    (mem.read)(index_va, (tris * 3 * index_bytes) as usize)
                        .ok_or("index buffer unreadable")?,
                )
            } else {
                None
            };
            let idx = |k: usize| -> u64 {
                match &indices {
                    None => k as u64,
                    Some(b) if index_bytes == 2 => {
                        u64::from(u16::from_le_bytes([b[2 * k], b[2 * k + 1]]))
                    }
                    Some(b) => {
                        u64::from(u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))
                    }
                }
            };
            for t in 0..tris as usize {
                let mut v = [[0f32; 3]; 3];
                for (c, vc) in v.iter_mut().enumerate() {
                    let p = vertex(mem, vertex_va, vertex_stride, vertex_format, idx(3 * t + c))
                        .ok_or("vertex buffer unreadable")?;
                    *vc = m.as_ref().map_or(p, |m| transform(m, p));
                }
                let mut bounds = Aabb::EMPTY;
                let mut bytes = Vec::with_capacity(TRIANGLE_BYTES as usize);
                for p in &v {
                    bounds.grow(*p);
                    for x in p {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                }
                bytes.extend_from_slice(&geom_index.to_le_bytes());
                bytes.extend_from_slice(&(t as u32).to_le_bytes());
                bytes.extend_from_slice(&u32::from(opaque).to_le_bytes());
                bytes.resize(TRIANGLE_BYTES as usize, 0);
                out.push(Leaf {
                    bounds,
                    kind: TYPE_TRIANGLE,
                    bytes,
                });
            }
        }
        AccelGeometry::Aabbs {
            count,
            va,
            stride,
            opaque,
        } => {
            for i in 0..count {
                let f = f32s(&(mem.read)(va + i * stride.max(24), 24).ok_or("AABB unreadable")?);
                let bounds = Aabb {
                    min: [f[0], f[1], f[2]],
                    max: [f[3], f[4], f[5]],
                };
                let mut bytes = Vec::with_capacity(AABB_BYTES as usize);
                for x in &f[..6] {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                bytes.extend_from_slice(&geom_index.to_le_bytes());
                bytes.extend_from_slice(&(i as u32).to_le_bytes());
                bytes.extend_from_slice(&u32::from(opaque).to_le_bytes());
                bytes.resize(AABB_BYTES as usize, 0);
                out.push(Leaf {
                    bounds,
                    kind: TYPE_PROCEDURAL,
                    bytes,
                });
            }
        }
    }
    Ok(())
}

/// `D3D12_RAYTRACING_INSTANCE_DESC`s → instance leaves, bounded by their
/// bottom levels' root bounds (from each bottom level's header).
fn leaves_of_instances(
    mem: &Memory<'_>,
    va: u64,
    count: u32,
    out: &mut Vec<Leaf>,
) -> Result<(), String> {
    for i in 0..u64::from(count) {
        let d = (mem.read)(va + 64 * i, 64).ok_or("instance descs unreadable")?;
        let xf = f32s(&d[..48]);
        let id_mask = u32::from_le_bytes(d[48..52].try_into().unwrap());
        let contrib_flags =
            sanitize_instance_contrib_flags(u32::from_le_bytes(d[52..56].try_into().unwrap()));
        let blas = u64::from_le_bytes(d[56..64].try_into().unwrap());
        if blas == 0 || id_mask >> 24 == 0 {
            continue; // null or fully masked: never hit
        }
        let h = (mem.read)(blas, HEADER_BYTES as usize).ok_or("bottom level unreadable")?;
        if u32::from_le_bytes(h[0..4].try_into().unwrap()) != MAGIC {
            return Err(format!(
                "instance {i}: bottom level at 0x{blas:x} is not a Strata BVH"
            ));
        }
        let rb = f32s(&h[32..56]);
        let mut bounds = Aabb::EMPTY;
        for c in 0..8 {
            let p = [
                if c & 1 == 0 { rb[0] } else { rb[3] },
                if c & 2 == 0 { rb[1] } else { rb[4] },
                if c & 4 == 0 { rb[2] } else { rb[5] },
            ];
            bounds.grow(transform(&xf, p));
        }
        let mut bytes = Vec::with_capacity(INSTANCE_BYTES as usize);
        bytes.extend_from_slice(&blas.to_le_bytes());
        for x in invert(&xf) {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        for x in &xf {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        bytes.extend_from_slice(&id_mask.to_le_bytes());
        bytes.extend_from_slice(&contrib_flags.to_le_bytes());
        bytes.resize(INSTANCE_BYTES as usize, 0);
        out.push(Leaf {
            bounds,
            kind: TYPE_INSTANCE,
            bytes,
        });
    }
    Ok(())
}

/// A node of the tree being built.
enum Node {
    Leaf(usize),
    Inner(Vec<Node>, Aabb),
}

impl Node {
    fn bounds(&self, leaves: &[Leaf]) -> Aabb {
        match self {
            Node::Leaf(i) => leaves[*i].bounds,
            Node::Inner(_, b) => *b,
        }
    }
}

/// Number of spatial bins used by the Surface Area Heuristic (SAH) splitter.
const SAH_BINS: usize = 8;

/// Splits `items` along the longest centroid-bounds axis using an 8-bin Surface
/// Area Heuristic (SAH), falling back to a median-centroid split on degenerate
/// or equal centroids.
fn split(leaves: &[Leaf], items: &mut [usize]) -> usize {
    if items.len() <= 2 {
        return items.len() / 2;
    }
    let mut cb = Aabb::EMPTY;
    for &i in items.iter() {
        cb.grow(leaves[i].bounds.centroid());
    }
    let axis = (0..3)
        .max_by(|&a, &b| {
            (cb.max[a] - cb.min[a])
                .partial_cmp(&(cb.max[b] - cb.min[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let extent = cb.max[axis] - cb.min[axis];
    if extent.is_finite() && extent > f32::EPSILON {
        let scale = SAH_BINS as f32 / extent;
        let bin_of = |leaf_idx: usize| -> usize {
            let c = leaves[leaf_idx].bounds.centroid()[axis];
            (((c - cb.min[axis]) * scale).max(0.0) as usize).min(SAH_BINS - 1)
        };
        let mut bin_bounds = [Aabb::EMPTY; SAH_BINS];
        let mut bin_counts = [0usize; SAH_BINS];
        for &i in items.iter() {
            let b = bin_of(i);
            bin_counts[b] += 1;
            bin_bounds[b] = bin_bounds[b].union(&leaves[i].bounds);
        }
        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_count = [0usize; SAH_BINS - 1];
        let mut acc_bounds = Aabb::EMPTY;
        let mut acc_count = 0usize;
        for s in 0..(SAH_BINS - 1) {
            if bin_counts[s] > 0 {
                acc_bounds = acc_bounds.union(&bin_bounds[s]);
                acc_count += bin_counts[s];
            }
            left_count[s] = acc_count;
            left_area[s] = if acc_count > 0 {
                acc_bounds.surface_area()
            } else {
                0.0
            };
        }
        let mut best_cost = f32::INFINITY;
        let mut best_split = None;
        let mut acc_bounds = Aabb::EMPTY;
        let mut acc_count = 0usize;
        for s in (0..(SAH_BINS - 1)).rev() {
            let r = s + 1;
            if bin_counts[r] > 0 {
                acc_bounds = acc_bounds.union(&bin_bounds[r]);
                acc_count += bin_counts[r];
            }
            let lc = left_count[s];
            if lc == 0 || acc_count == 0 {
                continue;
            }
            let cost = left_area[s] * (lc as f32) + acc_bounds.surface_area() * (acc_count as f32);
            if cost < best_cost {
                best_cost = cost;
                best_split = Some(s);
            }
        }
        if let Some(split_bin) = best_split {
            let mut left = 0usize;
            let mut right = items.len();
            while left < right {
                if bin_of(items[left]) <= split_bin {
                    left += 1;
                } else {
                    right -= 1;
                    items.swap(left, right);
                }
            }
            if left > 0 && left < items.len() {
                return left;
            }
        }
    }
    items.sort_by(|&a, &b| {
        leaves[a].bounds.centroid()[axis]
            .partial_cmp(&leaves[b].bounds.centroid()[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    items.len() / 2
}

/// A 4-wide tree over `items`: up to four groups, each split recursively.
fn build_node(leaves: &[Leaf], items: &mut [usize]) -> Node {
    if items.len() == 1 {
        return Node::Leaf(items[0]);
    }
    let mut groups: Vec<&mut [usize]> = vec![items];
    while groups.len() < 4 {
        let Some((gi, _)) = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.len() > 1)
            .max_by_key(|(_, g)| g.len())
        else {
            break;
        };
        let g = groups.swap_remove(gi);
        let mid = split(leaves, g);
        let (a, b) = g.split_at_mut(mid);
        groups.push(a);
        groups.push(b);
    }
    let children: Vec<Node> = groups.into_iter().map(|g| build_node(leaves, g)).collect();
    let bounds = children
        .iter()
        .fold(Aabb::EMPTY, |acc, c| acc.union(&c.bounds(leaves)));
    Node::Inner(children, bounds)
}

impl Node {
    fn leaf_count(&self) -> usize {
        match self {
            Node::Leaf(_) => 1,
            Node::Inner(c, _) => c.iter().map(Node::leaf_count).sum(),
        }
    }
}

/// IEEE half from `f32` (round-to-nearest; clamps to the finite range).
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    let h = ((exp as u32) << 10) | (man >> 13);
    let round = (man >> 12) & 1;
    sign | (h + round).min(0x7bff) as u16
}

fn count_inner(n: &Node) -> u64 {
    match n {
        Node::Leaf(_) => 0,
        Node::Inner(c, _) => 1 + c.iter().map(count_inner).sum::<u64>(),
    }
}

/// Upper bound on the bytes a structure over `prims` primitives takes.
pub fn max_size(prims: u64, leaf_bytes: u64) -> u64 {
    HEADER_BYTES + prims.max(1) * (BOX_BYTES + leaf_bytes)
}

/// Serializes the tree: box nodes first (root at `HEADER_BYTES`), then leaves.
fn serialize(root: &Node, leaves: &[Leaf]) -> (Vec<u8>, u32) {
    let inner = count_inner(root);
    let leaf_base = HEADER_BYTES + inner * BOX_BYTES;
    let mut leaf_off = Vec::with_capacity(leaves.len());
    let mut at = leaf_base;
    for l in leaves {
        leaf_off.push(at);
        at += l.bytes.len() as u64;
    }
    let total = at;
    let mut out = vec![0u8; total as usize];
    // Every node is 64-byte aligned, so `off / 8` has its low 3 bits free.
    let ptr = |off: u64, kind: u32| (off / 8) as u32 | kind;
    // Breadth-first placement of box nodes.
    let mut next_box = HEADER_BYTES;
    let mut queue: std::collections::VecDeque<(&Node, u64)> = std::collections::VecDeque::new();
    let root_ptr = match root {
        Node::Leaf(i) => ptr(leaf_off[*i], leaves[*i].kind),
        Node::Inner(..) => {
            queue.push_back((root, next_box));
            next_box += BOX_BYTES;
            ptr(HEADER_BYTES, TYPE_BOX)
        }
    };
    // (node, byte offset, parent pointer, depth)
    let mut queue: std::collections::VecDeque<(&Node, u64, u32, u16)> = queue
        .into_iter()
        .map(|(n, o)| (n, o, INVALID, 0u16))
        .collect();
    while let Some((node, off, parent, depth)) = queue.pop_front() {
        let Node::Inner(children, parent_bounds) = node else {
            continue;
        };
        let parent_sa = parent_bounds.surface_area().max(1e-12);
        let self_ptr = ptr(off, TYPE_BOX);
        let o = off as usize;
        let mut priors = [0u16; 4];
        for slot in 0..4 {
            let (p, b) = match children.get(slot) {
                Some(Node::Leaf(i)) => (ptr(leaf_off[*i], leaves[*i].kind), leaves[*i].bounds),
                Some(c @ Node::Inner(_, b)) => {
                    let child_off = next_box;
                    next_box += BOX_BYTES;
                    queue.push_back((c, child_off, self_ptr, depth.saturating_add(1)));
                    (ptr(child_off, TYPE_BOX), *b)
                }
                None => (
                    INVALID,
                    Aabb {
                        min: [0.0; 3],
                        max: [0.0; 3],
                    },
                ),
            };
            out[o + 4 * slot..o + 4 * slot + 4].copy_from_slice(&p.to_le_bytes());
            for a in 0..3 {
                let mn = 16 + 12 * slot + 4 * a;
                let mx = 64 + 12 * slot + 4 * a;
                out[o + mn..o + mn + 4].copy_from_slice(&b.min[a].to_le_bytes());
                out[o + mx..o + mx + 4].copy_from_slice(&b.max[a].to_le_bytes());
            }
            if p != INVALID {
                priors[slot] = f32_to_f16((b.surface_area() / parent_sa).clamp(0.0, 1.0));
            }
        }
        // Strata metadata in the Box32 trailer [112..128], which the RDNA2
        // box test never reads (see `strata_shader::bvh::Box32Meta`).
        let meta = strata_shader::bvh::Box32Meta {
            parent,
            depth,
            leaf_count: node.leaf_count().min(u16::MAX as usize) as u16,
            child_priors: priors,
        };
        out[o + 112..o + 128].copy_from_slice(&meta.to_bytes());
    }
    for (l, &off) in leaves.iter().zip(&leaf_off) {
        out[off as usize..off as usize + l.bytes.len()].copy_from_slice(&l.bytes);
    }
    (out, root_ptr)
}

/// Returns `true` when RT-Off BVH input/geometry prep skip is active
/// (`STRATA_BVH_INPUT_SKIP=1`, or ray tracing off, unless
/// `STRATA_BVH_INPUT_SKIP=0` or `STRATA_FORCE_BVH_BUILD=1`).
pub fn bvh_input_skip_enabled() -> bool {
    if let Ok(v) = crate::envx::var("STRATA_BVH_INPUT_SKIP") {
        let t = v.trim();
        if t == "1" || t.eq_ignore_ascii_case("true") {
            return true;
        }
        if t == "0" || t.eq_ignore_ascii_case("false") {
            return false;
        }
    }
    !cfg!(test) && !strata_gpu::raytracing::enabled() && !crate::hang_guard::bvh_builds_forced()
}

/// Writes a structure no ray hits where top-level build `b` goes. With ray tracing off nothing
/// builds structures, but a few passes that trace still run for the misses they write
/// (`CS_RaytraceVBuffer_*`, whose distances the materials read), and would walk whatever the memory
/// held: such a walk can never end on AMD cards.
pub fn write_empty(mem: &Memory<'_>, b: &AccelBuild) -> Result<u64, String> {
    build_with_skip(mem, b, true)
}

/// Builds `b` into title memory, honouring [`bvh_input_skip_enabled`].
pub fn build(mem: &Memory<'_>, b: &AccelBuild) -> Result<u64, String> {
    build_with_skip(mem, b, bvh_input_skip_enabled())
}

/// Builds `b` into title memory. When `skip_inputs` is `true` (RT-Off fast path),
/// skips all guest vertex/index/instance reads and writes a minimal valid empty
/// `SBVH` header so title memory stays well-formed without CPU geometry prep.
pub fn build_with_skip(mem: &Memory<'_>, b: &AccelBuild, skip_inputs: bool) -> Result<u64, String> {
    let mut leaves = Vec::new();
    if !skip_inputs {
        if b.top_level {
            leaves_of_instances(mem, b.instances.0, b.instances.1, &mut leaves)?;
        } else {
            for (gi, g) in b.geometries.iter().enumerate() {
                leaves_of_geometry(mem, g, gi as u32, &mut leaves)?;
            }
        }
    }
    let (mut bytes, root_ptr, bounds, inner) = if leaves.is_empty() {
        (
            vec![0u8; HEADER_BYTES as usize],
            INVALID,
            Aabb {
                min: [0.0; 3],
                max: [0.0; 3],
            },
            0,
        )
    } else {
        let mut items: Vec<usize> = (0..leaves.len()).collect();
        let root = build_node(&leaves, &mut items);
        let bounds = root.bounds(&leaves);
        let inner = count_inner(&root);
        let (bytes, root_ptr) = serialize(&root, &leaves);
        (bytes, root_ptr, bounds, inner)
    };
    let used = bytes.len() as u64;
    if b.dest_size != 0 && used > b.dest_size {
        return Err(format!(
            "needs {used} bytes, the destination has {}",
            b.dest_size
        ));
    }
    let mut header = Vec::with_capacity(HEADER_BYTES as usize);
    header.extend_from_slice(&MAGIC.to_le_bytes());
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&used.to_le_bytes());
    header.extend_from_slice(&(inner as u32).to_le_bytes());
    header.extend_from_slice(&root_ptr.to_le_bytes());
    header.extend_from_slice(&u32::from(b.top_level).to_le_bytes());
    header.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
    for x in bounds.min.iter().chain(&bounds.max) {
        header.extend_from_slice(&x.to_le_bytes());
    }
    // Build generation at `HEADER_BYTES - 8` (just before the root box):
    // BMA traversal shortcuts recorded against an older build are ignored.
    header.extend_from_slice(&next_build_id().to_le_bytes());
    header.resize(HEADER_BYTES as usize, 0);
    bytes[..HEADER_BYTES as usize].copy_from_slice(&header);
    if !(mem.write)(b.dest, &bytes) {
        return Err(format!("destination 0x{:x} is not title memory", b.dest));
    }
    Ok(used)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SbvhTriangleHit {
    pub node_pointer: u32,
    pub geometry_index: u32,
    pub primitive_index: u32,
    pub t: f32,
    pub barycentrics: [f32; 2],
    /// Reference triangle instruction result bits, in destination VGPR order.
    pub intersection_vgprs: [u32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SbvhQueryPath {
    HardwareVerified,
    SoftwareUnavailable,
    SoftwareMismatch,
}

/// Query a Strata-built opaque triangle snapshot, preserving the reference
/// leaf pointer and all four intersection register bits.
pub fn query_sbvh_opaque(
    runner: &strata_gpu::runner::ComputeRunner,
    bytes: &[u8],
    ray: &strata_shader::bvh::Ray,
) -> Result<Option<SbvhTriangleHit>, String> {
    query_sbvh_verified(Some(runner), bytes, ray).map(|(hit, _)| hit)
}

pub fn query_sbvh_verified(
    runner: Option<&strata_gpu::runner::ComputeRunner>,
    bytes: &[u8],
    ray: &strata_shader::bvh::Ray,
) -> Result<(Option<SbvhTriangleHit>, SbvhQueryPath), String> {
    let invalid = || "invalid or unsupported opaque triangle SBVH".to_string();
    let word = |offset: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
    };
    if word(0) != Some(MAGIC) || word(4) != Some(1) || word(24) != Some(0) {
        return Err(invalid());
    }
    let box_count = word(16).ok_or_else(invalid)? as usize;
    let root = word(20).ok_or_else(invalid)?;
    let leaf_count = word(28).ok_or_else(invalid)? as usize;
    let declared_size = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let header = HEADER_BYTES as usize;
    let box_size = BOX_BYTES as usize;
    let leaf_size = TRIANGLE_BYTES as usize;
    let leaf_base = box_count
        .checked_mul(box_size)
        .and_then(|size| size.checked_add(header))
        .ok_or_else(invalid)?;
    let expected_size = leaf_count
        .checked_mul(leaf_size)
        .and_then(|size| size.checked_add(leaf_base))
        .ok_or_else(invalid)?;
    if declared_size != expected_size as u64 || bytes.len() < expected_size {
        return Err(invalid());
    }
    if leaf_count == 0 {
        return if root == INVALID && box_count == 0 {
            Ok((None, SbvhQueryPath::SoftwareUnavailable))
        } else {
            Err(invalid())
        };
    }

    let mut stack = vec![root];
    let mut visited = vec![false; box_count + leaf_count];
    let mut triangles = Vec::with_capacity(leaf_count);
    let mut leaves = Vec::with_capacity(leaf_count);
    while let Some(node) = stack.pop() {
        let offset = ((node & !7) as usize).checked_mul(8).ok_or_else(invalid)?;
        let slot = match node & 7 {
            TYPE_BOX
                if (header..leaf_base).contains(&offset)
                    && (offset - header).is_multiple_of(box_size) =>
            {
                (offset - header) / box_size
            }
            TYPE_TRIANGLE
                if (leaf_base..expected_size).contains(&offset)
                    && (offset - leaf_base).is_multiple_of(leaf_size) =>
            {
                box_count + (offset - leaf_base) / leaf_size
            }
            _ => return Err(invalid()),
        };
        if std::mem::replace(&mut visited[slot], true) {
            return Err(invalid());
        }
        if slot < box_count {
            stack.extend(
                (0..4)
                    .filter_map(|child| word(offset + child * 4))
                    .filter(|&child| child != INVALID),
            );
        } else {
            if word(offset + 44) != Some(1) {
                return Err(invalid());
            }
            let triangle = std::array::from_fn(|vertex| {
                std::array::from_fn(|axis| {
                    f32::from_bits(word(offset + vertex * 12 + axis * 4).unwrap())
                })
            });
            triangles.push(triangle);
            leaves.push((node, word(offset + 36).unwrap(), word(offset + 40).unwrap()));
        }
    }
    if visited.contains(&false) {
        return Err(invalid());
    }
    if !ray.t_max.is_finite()
        || ray.t_max < 0.0
        || ray.dir == [0.0; 3]
        || !ray.origin.iter().chain(&ray.dir).all(|v| v.is_finite())
        || !triangles.iter().flatten().flatten().all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    let reference = triangles
        .iter()
        .zip(&leaves)
        .enumerate()
        .filter_map(
            |(index, (&[a, b, c], &(node_pointer, geometry_index, primitive_index)))| {
                let regs @ [num, den, u, v] = strata_shader::bvh::intersect_triangle(ray, a, b, c);
                if !regs.iter().all(|r| r.is_finite()) || den == 0.0 {
                    return None;
                }
                Some((
                    index,
                    SbvhTriangleHit {
                        node_pointer,
                        geometry_index,
                        primitive_index,
                        t: num / den,
                        barycentrics: [u / den, v / den],
                        intersection_vgprs: regs.map(f32::to_bits),
                    },
                ))
            },
        )
        .min_by(|a, b| {
            a.1.t
                .total_cmp(&b.1.t)
                .then(a.1.node_pointer.cmp(&b.1.node_pointer))
        });
    let Some(runner) = runner.filter(|runner| runner.ray_query) else {
        return Ok((
            reference.map(|(_, hit)| hit),
            SbvhQueryPath::SoftwareUnavailable,
        ));
    };
    let device_hit = runner
        .query_opaque_triangles(&triangles, ray.origin, ray.dir, ray.t_max)
        .map_err(|error| error.to_string())?;
    let verified = match (reference.as_ref(), device_hit) {
        (None, None) => true,
        (Some((index, expected)), Some(hit)) => {
            hit.primitive as usize == *index
                && (hit.t - expected.t).abs() <= 1e-5
                && hit
                    .barycentrics
                    .into_iter()
                    .zip(expected.barycentrics)
                    .all(|(a, b)| (a - b).abs() <= 1e-5)
        }
        _ => false,
    };
    let path = if verified {
        SbvhQueryPath::HardwareVerified
    } else {
        SbvhQueryPath::SoftwareMismatch
    };
    Ok((reference.map(|(_, hit)| hit), path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use strata_shader::bvh::{Box32Node, Ray, intersect_box32};

    /// A sparse byte memory for the builder.
    fn memory(m: &RefCell<HashMap<u64, u8>>) -> Memory<'_> {
        Memory {
            read: Box::new(move |a, n| {
                let m = m.borrow();
                (0..n as u64).map(|i| m.get(&(a + i)).copied()).collect()
            }),
            write: Box::new(move |a, b| {
                let mut m = m.borrow_mut();
                for (i, &x) in b.iter().enumerate() {
                    m.insert(a + i as u64, x);
                }
                true
            }),
        }
    }

    fn put(m: &RefCell<HashMap<u64, u8>>, at: u64, b: &[u8]) {
        let mut m = m.borrow_mut();
        for (i, &x) in b.iter().enumerate() {
            m.insert(at + i as u64, x);
        }
    }

    fn box_node(m: &RefCell<HashMap<u64, u8>>, at: u64) -> Box32Node {
        let r = |o: u64| {
            let m = m.borrow();
            let b: Vec<u8> = (0..4).map(|i| m[&(at + o + i)]).collect();
            b.try_into().unwrap()
        };
        Box32Node {
            children: std::array::from_fn(|i| u32::from_le_bytes(r(4 * i as u64))),
            bounds_min: std::array::from_fn(|i| {
                std::array::from_fn(|a| f32::from_le_bytes(r(16 + 12 * i as u64 + 4 * a as u64)))
            }),
            bounds_max: std::array::from_fn(|i| {
                std::array::from_fn(|a| f32::from_le_bytes(r(64 + 12 * i as u64 + 4 * a as u64)))
            }),
        }
    }

    #[test]
    fn a_built_bvh_is_traversed_by_the_intersection_reference() {
        // Ten unit triangles along +x at z = 5; a ray down -z at x = 7.25 must
        // reach exactly the leaf of triangle 7.
        let mem_cells = RefCell::new(HashMap::new());
        let mut verts = Vec::new();
        for t in 0..10 {
            let x = t as f32;
            for p in [[x, 0.0, 5.0], [x + 1.0, 0.0, 5.0], [x, 1.0, 5.0]] {
                for c in p {
                    verts.extend_from_slice(&f32::to_le_bytes(c));
                }
            }
        }
        put(&mem_cells, 0x1000, &verts);
        let mem = memory(&mem_cells);
        let job = AccelBuild {
            dest: 0x10_0000,
            dest_size: 0,
            top_level: false,
            geometries: vec![AccelGeometry::Triangles {
                transform: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: 30,
                index_va: 0,
                vertex_va: 0x1000,
                vertex_stride: 12,
                opaque: true,
            }],
            instances: (0, 0),
        };
        let used = build(&mem, &job).unwrap();
        assert!(used <= max_size(10, TRIANGLE_BYTES));

        let dir = [0.0f32, 0.0, -1.0];
        let ray = Ray {
            t_max: 100.0,
            origin: [7.25, 0.25, 10.0],
            dir,
            inv_dir: dir.map(|d| if d == 0.0 { f32::INFINITY } else { 1.0 / d }),
        };
        let header_root = {
            let m = mem_cells.borrow();
            let b: Vec<u8> = (0..4).map(|i| m[&(0x10_0000 + 20 + i)]).collect();
            u32::from_le_bytes(b.try_into().unwrap())
        };
        assert_eq!(header_root & 7, TYPE_BOX);
        let mut stack = vec![header_root];
        let mut hit_prims = Vec::new();
        while let Some(p) = stack.pop() {
            let off = u64::from(p & !7) * 8;
            if p & 7 == TYPE_BOX {
                let node = box_node(&mem_cells, 0x10_0000 + off);
                stack.extend(
                    intersect_box32(&ray, &node)
                        .into_iter()
                        .filter(|&c| c != INVALID),
                );
            } else {
                let m = mem_cells.borrow();
                let b: Vec<u8> = (0..4).map(|i| m[&(0x10_0000 + off + 40 + i)]).collect();
                hit_prims.push(u32::from_le_bytes(b.try_into().unwrap()));
            }
        }
        assert_eq!(hit_prims, [7]);
    }

    #[test]
    fn vulkan_ray_query_maps_hits_back_to_sbvh_leaves() {
        let Ok(runner) = strata_gpu::runner::ComputeRunner::new() else {
            eprintln!("Vulkan compute device unavailable");
            return;
        };
        if !runner.ray_query {
            eprintln!("Vulkan ray query unavailable");
            return;
        }
        let bytes = grid_bvh(4);
        let mut ray = Ray {
            t_max: 20.0,
            origin: [2.65, 1.25, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        };
        let (hit, path) = query_sbvh_verified(Some(&runner), &bytes, &ray).unwrap();
        assert_eq!(path, SbvhQueryPath::HardwareVerified);
        let (software, fallback) = query_sbvh_verified(None, &bytes, &ray).unwrap();
        assert_eq!(fallback, SbvhQueryPath::SoftwareUnavailable);
        assert_eq!(hit, software);
        let hit = hit.unwrap();
        assert_eq!(hit.geometry_index, 0);
        assert_eq!(hit.primitive_index, 12);
        let offset = ((hit.node_pointer & !7) * 8) as usize;
        let vertex = |i: usize| {
            std::array::from_fn(|axis| {
                let pos = offset + (i * 3 + axis) * 4;
                f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap())
            })
        };
        let [t, den, u, v] =
            strata_shader::bvh::intersect_triangle(&ray, vertex(0), vertex(1), vertex(2));
        assert_eq!(hit.intersection_vgprs, [t, den, u, v].map(f32::to_bits));
        assert!((hit.t - t / den).abs() < 1e-5);
        assert!((hit.barycentrics[0] - u / den).abs() < 1e-5);
        assert!((hit.barycentrics[1] - v / den).abs() < 1e-5);
        ray.origin[0] = -1.0;
        assert_eq!(query_sbvh_opaque(&runner, &bytes, &ray).unwrap(), None);
        let mut corrupted = bytes.clone();
        corrupted[offset + 44] = 0;
        assert!(query_sbvh_opaque(&runner, &corrupted, &ray).is_err());
    }

    /// Builds a `n × n` grid of quads (two triangles each) over `[0, n)²`
    /// at a gently varying height; returns the structure bytes.
    fn grid_bvh(n: u32) -> Vec<u8> {
        let mem_cells = RefCell::new(HashMap::new());
        let mut verts = Vec::new();
        let z = |x: f32, y: f32| 5.0 + 0.25 * ((x * 0.37).sin() + (y * 0.21).cos());
        for qy in 0..n {
            for qx in 0..n {
                let (x, y) = (qx as f32, qy as f32);
                let c = [
                    [x, y, z(x, y)],
                    [x + 1.0, y, z(x + 1.0, y)],
                    [x, y + 1.0, z(x, y + 1.0)],
                    [x + 1.0, y + 1.0, z(x + 1.0, y + 1.0)],
                ];
                for p in [c[0], c[1], c[2], c[2], c[1], c[3]] {
                    for v in p {
                        verts.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        put(&mem_cells, 0x1000, &verts);
        let mem = memory(&mem_cells);
        let job = AccelBuild {
            dest: 0x100_0000,
            dest_size: 0,
            top_level: false,
            geometries: vec![AccelGeometry::Triangles {
                transform: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: n * n * 6,
                index_va: 0,
                vertex_va: 0x1000,
                vertex_stride: 12,
                opaque: true,
            }],
            instances: (0, 0),
        };
        let used = build(&mem, &job).unwrap();
        let m = mem_cells.borrow();
        (0..used).map(|i| m[&(0x100_0000 + i)]).collect()
    }

    fn tri_leaf(bytes: &[u8], ray: &Ray, p: u32) -> Option<f32> {
        let (off, _) = strata_shader::bma::decode_ptr(p);
        let f = |i: usize| {
            let o = off as usize + 4 * i;
            f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap())
        };
        let v = |k: usize| [f(3 * k), f(3 * k + 1), f(3 * k + 2)];
        let [num, den, _, _] = strata_shader::bvh::intersect_triangle(ray, v(0), v(1), v(2));
        let t = num / den;
        (t.is_finite() && t >= 0.0 && t <= ray.t_max).then_some(t)
    }

    #[test]
    fn box_trailer_carries_parent_depth_and_priors() {
        let bytes = grid_bvh(8);
        let bvh = strata_shader::bma::Box32Bvh {
            bytes: &bytes,
            root: HEADER_BYTES,
        };
        let build_id = u32::from_le_bytes(
            bytes[BUILD_ID_OFFSET as usize..BUILD_ID_OFFSET as usize + 4]
                .try_into()
                .unwrap(),
        );
        assert_ne!(build_id, 0);
        let (root, meta) = bvh.node(HEADER_BYTES).unwrap();
        assert_eq!(meta.parent, INVALID);
        assert_eq!(meta.depth, 0);
        assert_eq!(meta.leaf_count, 128);
        let priors = meta.priors();
        for (c, p) in root.children.iter().zip(priors) {
            if *c != INVALID {
                assert!(p > 0.0 && p <= 1.0, "prior {p}");
            }
        }
        // Every box child points back at its parent, one level deeper.
        for &c in &root.children {
            let (off, kind) = strata_shader::bma::decode_ptr(c);
            if c != INVALID && kind == TYPE_BOX {
                let (_, m) = bvh.node(off).unwrap();
                assert_eq!(m.parent, (HEADER_BYTES / 8) as u32 | TYPE_BOX);
                assert_eq!(m.depth, 1);
            }
        }
    }

    /// The BMA pipeline (sampling, 3×3 mapping, shortcut traversal) on a
    /// Strata-built BVH: far fewer box tests, near-identical hits.
    #[test]
    fn bma_shortcuts_cut_box_tests_with_matching_hits() {
        use strata_shader::bma::{BmaConfig, Box32Bvh, render_reference};
        let bytes = grid_bvh(32);
        let bvh = Box32Bvh {
            bytes: &bytes,
            root: HEADER_BYTES,
        };
        let (w, h) = (128u32, 128u32);
        let dir = [0.0f32, 0.0, -1.0];
        let ray_at = |x: u32, y: u32| Ray {
            t_max: 100.0,
            origin: [(x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0, 10.0],
            dir,
            inv_dir: dir.map(|d| if d == 0.0 { f32::INFINITY } else { 1.0 / d }),
        };
        let leaf = |r: &Ray, p: u32| tri_leaf(&bytes, r, p);
        // Exact: every pixel from the root.
        let mut exact = Vec::new();
        let mut exact_tests = 0u64;
        for y in 0..h {
            for x in 0..w {
                let r = ray_at(x, y);
                let (hit, n) = bvh.closest_hit(HEADER_BYTES, &r, |p| leaf(&r, p), |_, _| {});
                exact.push(hit);
                exact_tests += u64::from(n);
            }
        }
        let cfg = BmaConfig {
            threshold: 0.9,
            tile: 8,
            ..BmaConfig::default()
        };
        let (bma, bma_tests) = render_reference(&bvh, &cfg, w, h, ray_at, leaf);
        let same = exact
            .iter()
            .zip(&bma)
            .filter(|(a, b)| a.map(|x| x.1) == b.map(|x| x.1))
            .count();
        let agree = same as f64 / exact.len() as f64;
        eprintln!("BMA: {bma_tests} vs {exact_tests} box tests, {agree:.4} hits agree");
        assert!(agree >= 0.98, "only {agree:.4} of pixels agree");
        assert!(
            bma_tests * 10 < exact_tests * 9,
            "BMA {bma_tests} vs exact {exact_tests} box tests"
        );
        // Threshold 1.0 only shortcuts where all nine neighbours agree.
        let strict = BmaConfig {
            threshold: 1.0,
            ..cfg
        };
        let (s, _) = render_reference(&bvh, &strict, w, h, ray_at, leaf);
        let strict_same = exact
            .iter()
            .zip(&s)
            .filter(|(a, b)| a.map(|x| x.1) == b.map(|x| x.1))
            .count();
        assert!(strict_same >= same);
    }

    #[test]
    fn rt_off_bvh_input_skip_avoids_geometry_reads_and_writes_valid_header() {
        let read_calls = std::sync::atomic::AtomicUsize::new(0);
        let written = std::cell::RefCell::new(Vec::<u8>::new());
        let mem = Memory {
            read: Box::new(|_, _| {
                read_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            }),
            write: Box::new(|_, data| {
                *written.borrow_mut() = data.to_vec();
                true
            }),
        };
        let build_desc = AccelBuild {
            dest: 0x1000_0000,
            dest_size: 4096,
            top_level: false,
            instances: (0, 0),
            geometries: vec![AccelGeometry::Triangles {
                vertex_va: 0x2000_0000,
                vertex_count: 3,
                vertex_stride: 12,
                vertex_format: 6,
                index_va: 0,
                index_count: 0,
                index_format: 0,
                transform: 0,
                opaque: true,
            }],
        };
        let used = build_with_skip(&mem, &build_desc, true).expect("skip build succeeds");
        assert_eq!(used, HEADER_BYTES);
        assert_eq!(read_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
        let bytes = written.borrow();
        assert_eq!(bytes.len(), HEADER_BYTES as usize);
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
            INVALID
        );
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0);
    }

    #[test]
    fn flag_sanitization_masks_invalid_console_bits() {
        assert_eq!(sanitize_build_flags(0xFFFF_FFFF), 0x3F);
        assert_eq!(sanitize_build_flags(0xC0 | 0x05), 0x05);
        assert_eq!(sanitize_geometry_flags(0xFFFF_FFFF), 0x3);
        assert_eq!(sanitize_geometry_flags(0xFC | 0x02), 0x02);
        assert_eq!(sanitize_instance_flags(0xCF), 0x0F);
        assert_eq!(sanitize_instance_flags(0xC0), 0x00);
        assert_eq!(sanitize_instance_contrib_flags(0xCF12_3456), 0x0F12_3456);

        // Verify TLAS instance build strips 0xC0 from the flags byte while keeping contribution.
        let mem_cells = RefCell::new(HashMap::new());
        let mut blas_hdr = vec![0u8; HEADER_BYTES as usize];
        blas_hdr[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        for (i, v) in [0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0].iter().enumerate() {
            blas_hdr[32 + 4 * i..36 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        put(&mem_cells, 0x2000, &blas_hdr);

        let mut inst = vec![0u8; 64];
        for (i, v) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            inst[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        // InstanceID = 0x123456, InstanceMask = 0xFF
        inst[48..52].copy_from_slice(&0xFF12_3456u32.to_le_bytes());
        // Contribution = 0x00ABCDEF, Flags = 0xC5 (invalid 0xC0 + valid 0x05)
        inst[52..56].copy_from_slice(&0xC5AB_CDEFu32.to_le_bytes());
        inst[56..64].copy_from_slice(&0x2000u64.to_le_bytes());
        put(&mem_cells, 0x3000, &inst);

        let mem = memory(&mem_cells);
        let mut leaves = Vec::new();
        leaves_of_instances(&mem, 0x3000, 1, &mut leaves).unwrap();
        assert_eq!(leaves.len(), 1);
        // Instance leaf layout: 8B blas + 48B inv_xf + 48B xf + 4B id_mask + 4B contrib_flags
        let stored = u32::from_le_bytes(leaves[0].bytes[108..112].try_into().unwrap());
        assert_eq!(stored, 0x05AB_CDEF);
    }

    #[test]
    fn sah_split_separates_spatial_clusters_and_handles_degenerate_centroids() {
        let make_leaf = |x: f32| Leaf {
            bounds: Aabb {
                min: [x, 0.0, 0.0],
                max: [x + 0.1, 0.1, 0.1],
            },
            kind: TYPE_TRIANGLE,
            bytes: Vec::new(),
        };
        // 16 leaves clustered near x=0..1 and 2 leaves far away at x=100..101.
        let mut leaves: Vec<Leaf> = (0..16).map(|i| make_leaf(i as f32 * 0.05)).collect();
        leaves.push(make_leaf(100.0));
        leaves.push(make_leaf(100.5));
        let mut items: Vec<usize> = (0..leaves.len()).collect();
        let mid = split(&leaves, &mut items);
        assert_eq!(
            mid, 16,
            "SAH should separate the 16-leaf cluster from the 2 outliers"
        );

        // Degenerate identical centroids must fall back cleanly to median split.
        let same: Vec<Leaf> = (0..8).map(|_| make_leaf(5.0)).collect();
        let mut same_items: Vec<usize> = (0..same.len()).collect();
        let same_mid = split(&same, &mut same_items);
        assert_eq!(same_mid, 4);
    }
}
