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
//! | 64.. | 4-wide box nodes, 128 bytes, as the console's (`strata_shader::bvh`): child pointers `[u32; 4]`, child `i`'s min at `16 + 24i`, max at `28 + 24i`, 16 bytes of our own ([`strata_shader::bvh::Box32Meta`]) |
//! | .. | leaves: triangles (64 bytes: three vertices, geometry index, primitive index, flags, and at 60 the byte that names the corners of the two weights), AABBs (64 bytes: min, max, geometry, primitive), instances (128 bytes: bottom level address, world-to-object and object-to-world 3x4, ID/mask, contribution/flags) |
//!
//! Child pointers follow the RDNA2 convention of a node pointer: the byte
//! offset from the base divided by 8, with the node type in the low three
//! bits (0 triangle, 5 box, 6 instance, 7 procedural); `u32::MAX` is empty.
//! The header and the instance leaves are Strata's own: a program of the
//! title's walks what the title's builder made (`crate::bvh_builder`).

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
                bytes.resize(TRIANGLE_BYTES as usize - 4, 0);
                // The weights are those of corners 1 and 2.
                bytes.extend_from_slice(&(1u32 | 2 << 2).to_le_bytes());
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
        let mut hold = |b: &[f32]| {
            for c in 0..8 {
                let p = [
                    if c & 1 == 0 { b[0] } else { b[3] },
                    if c & 2 == 0 { b[1] } else { b[4] },
                    if c & 4 == 0 { b[2] } else { b[5] },
                ];
                bounds.grow(transform(&xf, p));
            }
        };
        // The boxes of the root's children, turned, take less room than the
        // root's own: a turned box around a turned box is mostly air.
        let root = u32::from_le_bytes(h[20..24].try_into().unwrap());
        let inside = (root == (HEADER_BYTES / 8) as u32 | TYPE_BOX)
            .then(|| (mem.read)(blas + HEADER_BYTES, 112))
            .flatten();
        match inside {
            Some(n) => {
                for c in 0..4 {
                    if n[4 * c..4 * c + 4] != INVALID.to_le_bytes() {
                        hold(&f32s(&n[16 + 24 * c..40 + 24 * c]));
                    }
                }
            }
            None => hold(&rb),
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

/// Bins an axis is cut into for a split.
const SAH_BINS: usize = 16;
/// Up to this many leaves every split of every axis is tried.
const SWEEP_MOST: usize = 24;
/// From this many leaves on, the groups of a node are built side by side.
const PARALLEL_LEAST: usize = 4096;

/// Bounds in the form the splits work on: four lanes, which the compiler
/// turns into one SSE minimum and one maximum a leaf.
#[derive(Clone, Copy)]
struct Bounds4 {
    min: [f32; 4],
    max: [f32; 4],
}

impl Bounds4 {
    const EMPTY: Bounds4 = Bounds4 {
        min: [f32::INFINITY; 4],
        max: [f32::NEG_INFINITY; 4],
    };

    #[inline]
    fn add(&mut self, o: &Bounds4) {
        for a in 0..4 {
            self.min[a] = if o.min[a] < self.min[a] {
                o.min[a]
            } else {
                self.min[a]
            };
            self.max[a] = if o.max[a] > self.max[a] {
                o.max[a]
            } else {
                self.max[a]
            };
        }
    }

    /// Half the surface; 0 when empty.
    #[inline]
    fn area(&self) -> f32 {
        let d: [f32; 3] = std::array::from_fn(|a| (self.max[a] - self.min[a]).max(0.0));
        d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
    }
}

/// A leaf as the splits see it.
#[derive(Clone, Copy)]
struct Item {
    bounds: Bounds4,
    /// Twice the middle.
    mid: [f32; 4],
    leaf: usize,
}

impl Item {
    fn of(leaf: usize, b: &Aabb) -> Self {
        let four = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        let bounds = Bounds4 {
            min: four(b.min),
            max: four(b.max),
        };
        Self {
            bounds,
            mid: std::array::from_fn(|a| bounds.min[a] + bounds.max[a]),
            leaf,
        }
    }
}

/// Splits `items` in two where the surface area heuristic (the chance a ray
/// meets a half times the leaves in it) is least: every place on every axis
/// for a few items, [`SAH_BINS`] bins on every axis for many. Returns the
/// first half's length; items that all lie in one spot are cut in the middle.
fn split(items: &mut [Item]) -> usize {
    let n = items.len();
    if n <= 2 {
        return n / 2;
    }
    if n <= SWEEP_MOST {
        return sweep(items);
    }
    let (mut low, mut high) = ([f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
    for i in items.iter() {
        for a in 0..4 {
            low[a] = low[a].min(i.mid[a]);
            high[a] = high[a].max(i.mid[a]);
        }
    }
    let scale: [f32; 4] = std::array::from_fn(|a| {
        let extent = high[a] - low[a];
        if extent.is_finite() && extent > f32::EPSILON {
            SAH_BINS as f32 / extent
        } else {
            0.0
        }
    });
    let bin = |i: &Item, a: usize| (((i.mid[a] - low[a]) * scale[a]) as usize).min(SAH_BINS - 1);
    let mut bins = [[(Bounds4::EMPTY, 0u32); SAH_BINS]; 3];
    for i in items.iter() {
        for (a, bins) in bins.iter_mut().enumerate() {
            let b = &mut bins[bin(i, a)];
            b.0.add(&i.bounds);
            b.1 += 1;
        }
    }
    // (cost, axis, last bin of the first half)
    let mut best = (f32::INFINITY, 0, 0);
    for (a, bins) in bins.iter().enumerate() {
        if scale[a] == 0.0 {
            continue;
        }
        let mut first = [0.0f32; SAH_BINS];
        let (mut acc, mut count) = (Bounds4::EMPTY, 0);
        for (cost, (b, c)) in first.iter_mut().zip(bins) {
            acc.add(b);
            count += c;
            *cost = if count == 0 {
                f32::INFINITY
            } else {
                acc.area() * count as f32
            };
        }
        let (mut acc, mut count) = (Bounds4::EMPTY, 0);
        for k in (1..SAH_BINS).rev() {
            acc.add(&bins[k].0);
            count += bins[k].1;
            if count > 0 {
                let cost = first[k - 1] + acc.area() * count as f32;
                if cost < best.0 {
                    best = (cost, a, k - 1);
                }
            }
        }
    }
    if best.0.is_finite() {
        let (mut left, mut right) = (0, n);
        while left < right {
            if bin(&items[left], best.1) <= best.2 {
                left += 1;
            } else {
                right -= 1;
                items.swap(left, right);
            }
        }
        if left > 0 && left < n {
            return left;
        }
    }
    n / 2
}

/// [`split`] over every place on every axis.
fn sweep(items: &mut [Item]) -> usize {
    let n = items.len();
    let mut best = (f32::INFINITY, 0, n / 2);
    let mut last = 0;
    for a in 0..3 {
        items.sort_unstable_by(|x, y| x.mid[a].total_cmp(&y.mid[a]).then(x.leaf.cmp(&y.leaf)));
        last = a;
        let mut first = [0.0f32; SWEEP_MOST];
        let mut acc = Bounds4::EMPTY;
        for (k, i) in items.iter().enumerate() {
            acc.add(&i.bounds);
            first[k] = acc.area() * (k + 1) as f32;
        }
        let mut acc = Bounds4::EMPTY;
        for k in (1..n).rev() {
            acc.add(&items[k].bounds);
            let cost = first[k - 1] + acc.area() * (n - k) as f32;
            // Of splits as good, the one nearer the middle: things in one spot
            // would peel off one by one.
            let uneven = |k: usize| (2 * k).abs_diff(n);
            if cost < best.0 * 0.9999 || cost <= best.0 && uneven(k) < uneven(best.2) {
                best = (cost, a, k);
            }
        }
    }
    if best.1 != last {
        let a = best.1;
        items.sort_unstable_by(|x, y| x.mid[a].total_cmp(&y.mid[a]).then(x.leaf.cmp(&y.leaf)));
    }
    best.2
}

fn bounds_of(items: &[Item]) -> Bounds4 {
    let mut b = Bounds4::EMPTY;
    for i in items {
        b.add(&i.bounds);
    }
    b
}

/// The tree over all of `leaves`: split in two from the top ([`split`]), its
/// costly parts moved to where they cost least if it is `kept` ([`reinsert`]),
/// then made four-wide ([`widen`]).
fn tree(leaves: &[Leaf], kept: bool) -> Node {
    let mut items: Vec<Item> = leaves
        .iter()
        .enumerate()
        .map(|(k, l)| Item::of(k, &l.bounds))
        .collect();
    let mut nodes = vec![Pair::EMPTY; 2 * items.len() - 1];
    halve(&mut items, &mut nodes, 0, NONE);
    if kept {
        reinsert(&mut nodes);
    }
    widen(&nodes, 0)
}

const NONE: u32 = u32::MAX;

/// A node of the two-wide tree: with two children, or a leaf.
#[derive(Clone, Copy)]
struct Pair {
    bounds: Bounds4,
    parent: u32,
    kids: [u32; 2],
    /// The leaf's index; [`NONE`] for a node with children.
    leaf: u32,
}

impl Pair {
    const EMPTY: Pair = Pair {
        bounds: Bounds4::EMPTY,
        parent: NONE,
        kids: [NONE; 2],
        leaf: NONE,
    };
}

/// The two-wide tree over `items` in `nodes`, the first of which is node `at`
/// of the whole: `n` items take `2n - 1` in a row, so parts are built side by
/// side.
fn halve(items: &mut [Item], nodes: &mut [Pair], at: u32, parent: u32) {
    let (own, rest) = nodes.split_first_mut().expect("a node an item");
    own.parent = parent;
    if let [only] = items {
        own.bounds = only.bounds;
        own.leaf = only.leaf as u32;
        return;
    }
    own.bounds = bounds_of(items);
    let many = items.len();
    let mid = split(items);
    let (a, b) = items.split_at_mut(mid);
    let (left, right) = rest.split_at_mut(2 * mid - 1);
    own.kids = [at + 1, at + 2 * mid as u32];
    let [ka, kb] = own.kids;
    if many >= PARALLEL_LEAST {
        std::thread::scope(|s| {
            s.spawn(move || halve(a, left, ka, at));
            halve(b, right, kb, at);
        });
    } else {
        halve(a, left, ka, at);
        halve(b, right, kb, at);
    }
}

/// Nodes taken out and put back a round, at most, and the rounds. The costly
/// ones are few and near the top; past these little more is won.
const MOVED_MOST: usize = 4096;
const MOVE_ROUNDS: usize = 2;
/// Places looked at for one of them, at most.
const PLACES_MOST: usize = 64;
/// Up to this many leaves a tree is always worth the moves.
const MOVED_ALWAYS: usize = 256;

/// Whether a tree of `leaves` built at `dest` is likely to be kept: one built
/// there again is of something that moves (a body, the instances), and is gone
/// before the moves have paid.
fn likely_kept(dest: u64, leaves: usize) -> bool {
    static BUILT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    if strata_shader::bma::shader_instrumentation_enabled() {
        // Its shortcuts take neighbours in space for neighbours in the tree.
        return false;
    }
    let mut built = BUILT.lock().unwrap_or_else(|e| e.into_inner());
    if built.len() >= 1 << 16 {
        built.clear();
    }
    let again = built.insert(dest, leaves) == Some(leaves);
    !again || leaves <= MOVED_ALWAYS
}

/// Takes the nodes with the largest boxes out, one at a time, and puts each
/// where the sum of all boxes' surfaces, what a ray's way through the tree
/// costs, grows least (Bittner et al. 2013, insertion-based optimisation). It
/// may go back where it was, so the tree never gets worse. Splitting from the
/// top cannot see that a long thin thing belongs with another across a cut.
fn reinsert(nodes: &mut [Pair]) {
    if nodes.len() < 7 {
        return;
    }
    let mut heap = std::collections::BinaryHeap::new();
    let mut order: Vec<(f32, u32)> = Vec::new();
    for _ in 0..MOVE_ROUNDS {
        order.clear();
        order.extend((1..nodes.len() as u32).map(|k| (nodes[k as usize].bounds.area(), k)));
        let most = MOVED_MOST.min(order.len());
        if most < order.len() {
            order.select_nth_unstable_by(most, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            order.truncate(most);
        }
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut moved = 0;
        for &(_, x) in &order {
            moved += usize::from(replace(nodes, x, &mut heap));
        }
        if moved * 50 < order.len() {
            break;
        }
    }
}

/// A place in the search of [`replace`]: the least that putting the node at or
/// below `node` adds above it. The heap gives the smallest first.
#[derive(PartialEq)]
struct Place {
    added: f32,
    node: u32,
}
impl Eq for Place {}
impl Ord for Place {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.added.total_cmp(&self.added).then(o.node.cmp(&self.node))
    }
}
impl PartialOrd for Place {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// Works out the boxes from `at` up to the root again.
fn refit(nodes: &mut [Pair], mut at: u32) {
    while at != NONE {
        let [a, b] = nodes[at as usize].kids;
        let mut bounds = nodes[a as usize].bounds;
        bounds.add(&nodes[b as usize].bounds);
        nodes[at as usize].bounds = bounds;
        at = nodes[at as usize].parent;
    }
}

fn swap_kid(nodes: &mut [Pair], parent: u32, from: u32, to: u32) {
    for k in &mut nodes[parent as usize].kids {
        if *k == from {
            *k = to;
        }
    }
    nodes[to as usize].parent = parent;
}

/// Takes node `x` out of the tree and puts it where it costs least; whether
/// that is another place.
fn replace(nodes: &mut [Pair], x: u32, heap: &mut std::collections::BinaryHeap<Place>) -> bool {
    let p = nodes[x as usize].parent;
    // The root's own children stay: node 0 is the root for good.
    if p == NONE || nodes[p as usize].parent == NONE {
        return false;
    }
    let g = nodes[p as usize].parent;
    let [a, b] = nodes[p as usize].kids;
    let sibling = if a == x { b } else { a };
    swap_kid(nodes, g, p, sibling);
    refit(nodes, g);

    let bounds = nodes[x as usize].bounds;
    let own = bounds.area();
    let beside = |nodes: &[Pair], n: u32| {
        let mut both = nodes[n as usize].bounds;
        both.add(&bounds);
        both.area()
    };
    // The old place first: a new one has to be better.
    let mut above = 0.0;
    let mut up = nodes[sibling as usize].parent;
    while up != NONE {
        above += beside(nodes, up) - nodes[up as usize].bounds.area();
        up = nodes[up as usize].parent;
    }
    let mut best = ((above + beside(nodes, sibling)) * 0.9999, sibling);
    heap.clear();
    let root = beside(nodes, 0) - nodes[0].bounds.area();
    heap.extend(nodes[0].kids.map(|node| Place { added: root, node }));
    for _ in 0..PLACES_MOST {
        let Some(Place { added, node }) = heap.pop() else {
            break;
        };
        if added + own >= best.0 {
            break;
        }
        let all = added + beside(nodes, node);
        if all < best.0 {
            best = (all, node);
        }
        let n = &nodes[node as usize];
        let added = all - n.bounds.area();
        if n.leaf == NONE && added + own < best.0 {
            heap.extend(n.kids.map(|node| Place { added, node }));
        }
    }
    let to = best.1;
    let above = nodes[to as usize].parent;
    swap_kid(nodes, above, to, p);
    nodes[p as usize].kids = [to, x];
    nodes[to as usize].parent = p;
    nodes[x as usize].parent = p;
    refit(nodes, p);
    to != sibling
}

/// The four-wide tree over the two-wide one's: of a node's children the one
/// with the largest box is opened next, as most rays would have to anyway. (The
/// set of boxes with the least surface, found by dynamic programming, had rays
/// test as many boxes and more triangles.)
fn widen(nodes: &[Pair], at: u32) -> Node {
    let n = &nodes[at as usize];
    if n.leaf != NONE {
        return Node::Leaf(n.leaf as usize);
    }
    let mut kids = n.kids.to_vec();
    while kids.len() < 4 {
        let area = |k: usize| nodes[kids[k] as usize].bounds.area();
        let Some(largest) = (0..kids.len())
            .filter(|&k| nodes[kids[k] as usize].leaf == NONE)
            .max_by(|&x, &y| area(x).total_cmp(&area(y)))
        else {
            break;
        };
        let opened = kids.swap_remove(largest);
        kids.extend(nodes[opened as usize].kids);
    }
    let three = |v: [f32; 4]| [v[0], v[1], v[2]];
    let bounds = Aabb {
        min: three(n.bounds.min),
        max: three(n.bounds.max),
    };
    let children = kids.into_iter().map(|k| widen(nodes, k)).collect();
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
                let mn = 16 + 24 * slot + 4 * a;
                let mx = 28 + 24 * slot + 4 * a;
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
        let root = tree(&leaves, likely_kept(b.dest, leaves.len()));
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
                std::array::from_fn(|a| f32::from_le_bytes(r(16 + 24 * i as u64 + 4 * a as u64)))
            }),
            bounds_max: std::array::from_fn(|i| {
                std::array::from_fn(|a| f32::from_le_bytes(r(28 + 24 * i as u64 + 4 * a as u64)))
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

    /// A structure over a town of sorts: ground, buildings of many sizes,
    /// long thin poles, and small things in heaps (~20,000 triangles).
    fn town_bvh() -> Vec<u8> {
        let mut state = 0x9e37_79b9u32;
        let mut random = move |n: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 4096) as f32 / 4096.0 * n as f32
        };
        let mut verts: Vec<u8> = Vec::new();
        let mut boxed = |low: [f32; 3], high: [f32; 3]| {
            let c = |k: usize| -> [f32; 3] {
                std::array::from_fn(|a| if k >> a & 1 == 0 { low[a] } else { high[a] })
            };
            for f in [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
                [0, 1, 4, 5],
                [2, 3, 6, 7],
                [0, 2, 4, 6],
                [1, 3, 5, 7],
            ] {
                for k in [f[0], f[1], f[2], f[2], f[1], f[3]] {
                    verts.extend(c(k).iter().flat_map(|v| v.to_le_bytes()));
                }
            }
        };
        boxed([0.0, 0.0, -1.0], [200.0, 200.0, 0.0]);
        for _ in 0..200 {
            let (x, y) = (random(190), random(190));
            boxed(
                [x, y, 0.0],
                [x + 2.0 + random(12), y + 2.0 + random(12), 3.0 + random(40)],
            );
        }
        for _ in 0..200 {
            let (x, y) = (random(200), random(200));
            boxed([x, y, 0.0], [x + 0.1, y + 0.1, 8.0]);
        }
        for _ in 0..60 {
            let (x, y) = (random(195), random(195));
            for _ in 0..20 {
                let at = [x + random(4), y + random(4), random(2)];
                boxed(at, at.map(|v| v + 0.2));
            }
        }
        let mem_cells = RefCell::new(HashMap::new());
        put(&mem_cells, 0x1000, &verts);
        let mem = memory(&mem_cells);
        let job = AccelBuild {
            dest: 0x7000_0000,
            dest_size: 0,
            top_level: false,
            geometries: vec![AccelGeometry::Triangles {
                transform: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: (verts.len() / 12) as u32,
                index_va: 0,
                vertex_va: 0x1000,
                vertex_stride: 12,
                opaque: true,
            }],
            instances: (0, 0),
        };
        let used = build(&mem, &job).unwrap();
        let m = mem_cells.borrow();
        (0..used).map(|i| m[&(0x7000_0000 + i)]).collect()
    }

    #[test]
    fn a_ray_through_a_town_meets_few_boxes() {
        let bytes = town_bvh();
        let bvh = strata_shader::bma::Box32Bvh {
            bytes: &bytes,
            root: HEADER_BYTES,
        };
        let (mut boxes, mut leaves, mut hits) = (0u64, 0u64, 0u32);
        // A picture from above the street, and a bounce from what it shows.
        for y in 0..96 {
            for x in 0..96 {
                let mut origin = [2.0f32, 2.0, 12.0];
                let mut dir = [
                    1.0,
                    (x as f32 + 0.5) / 48.0 - 0.02,
                    (y as f32 + 0.5) / 120.0 - 0.55,
                ];
                for bounce in 0..2 {
                    let ray = Ray {
                        t_max: 1000.0,
                        origin,
                        dir,
                        inv_dir: dir.map(|d| 1.0 / d),
                    };
                    let (hit, n) = bvh.closest_hit(
                        HEADER_BYTES,
                        &ray,
                        |p| {
                            leaves += 1;
                            tri_leaf(&bytes, &ray, p)
                        },
                        |_, _| {},
                    );
                    boxes += u64::from(n);
                    let Some((t, _)) = hit else { break };
                    hits += 1;
                    for a in 0..3 {
                        origin[a] += dir[a] * t * 0.999;
                    }
                    let turn = (x * 7 + y * 13 + bounce) as f32;
                    dir = [
                        turn.sin(),
                        turn.cos(),
                        0.35 + 0.5 * (turn * 0.7).sin().abs(),
                    ];
                }
            }
        }
        let rays = f64::from(96 * 96 + hits);
        eprintln!(
            "town: {} triangles, {hits} hits, {:.2} boxes and {:.2} triangles a ray",
            u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
            boxes as f64 / rays,
            leaves as f64 / rays,
        );
        // 13.9 and 2.3 when a split looked at one axis and the group with
        // the most leaves was opened first; 7.9 and 1.7 without the moves.
        assert!((boxes as f64) < 7.3 * rays && (leaves as f64) < 1.5 * rays);

        // Rays from anywhere to anywhere.
        let (mut boxes, mut leaves) = (0u64, 0u64);
        let mut seed = 7u32;
        let mut any = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        for _ in 0..20_000 {
            let origin = [any() * 200.0, any() * 200.0, any() * 30.0 + 0.1];
            let dir = [any() - 0.5, any() - 0.5, (any() - 0.5) * 0.6];
            let ray = Ray {
                t_max: 1000.0,
                origin,
                dir,
                inv_dir: dir.map(|d| 1.0 / d),
            };
            let (_, n) = bvh.closest_hit(
                HEADER_BYTES,
                &ray,
                |p| {
                    leaves += 1;
                    tri_leaf(&bytes, &ray, p)
                },
                |_, _| {},
            );
            boxes += u64::from(n);
        }
        eprintln!(
            "anywhere: {:.2} boxes and {:.2} triangles a ray",
            boxes as f64 / 2e4,
            leaves as f64 / 2e4
        );
        // 11.5 without the moves.
        assert!(boxes < 10_600 * 20);

        // Built there again, it is something that moves: no moves.
        let bytes = town_bvh();
        let bvh = strata_shader::bma::Box32Bvh {
            bytes: &bytes,
            root: HEADER_BYTES,
        };
        // The picture alone, each ray started where its neighbours' paths
        // agree (`strata_shader::bma`): far fewer tests, but some rays miss
        // what they should hit. A sample notes the first node it opens at each
        // depth, which need not hold its hit. So this stays off by default.
        use strata_shader::bma::{BmaConfig, render_reference};
        let eye = |x: u32, y: u32| {
            let dir = [
                1.0,
                (x as f32 + 0.5) / 80.0 - 0.02,
                (y as f32 + 0.5) / 200.0 - 0.55,
            ];
            Ray {
                t_max: 1000.0,
                origin: [2.0, 2.0, 12.0],
                dir,
                inv_dir: dir.map(|d| 1.0 / d),
            }
        };
        let leaf = |r: &Ray, p: u32| tri_leaf(&bytes, r, p);
        let picture = |threshold: f32| {
            let cfg = BmaConfig {
                threshold,
                tile: 8,
                ..BmaConfig::default()
            };
            render_reference(&bvh, &cfg, 160, 160, eye, leaf)
        };
        let mut exact = 0u64;
        let mut truth = Vec::new();
        for y in 0..160 {
            for x in 0..160 {
                let r = eye(x, y);
                let (hit, n) = bvh.closest_hit(HEADER_BYTES, &r, |p| leaf(&r, p), |_, _| {});
                truth.push(hit.map(|h| h.0));
                exact += u64::from(n);
            }
        }
        for threshold in [0.5, 1.0] {
            let (out, tests) = picture(threshold);
            let wrong = truth
                .iter()
                .zip(&out)
                .filter(|(a, b)| **a != b.map(|h| h.0))
                .count();
            eprintln!(
                "shortcuts at {threshold}: {:.1}% of {exact} box tests, {:.3}% of pixels wrong",
                100.0 * tests as f64 / exact as f64,
                100.0 * wrong as f64 / truth.len() as f64,
            );
            assert!(tests * 3 < exact && wrong * 12 < truth.len());
        }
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
        let items = |leaves: &[Leaf]| -> Vec<Item> {
            let of = |(k, l): (usize, &Leaf)| Item::of(k, &l.bounds);
            leaves.iter().enumerate().map(of).collect()
        };
        let mid = split(&mut items(&leaves));
        assert_eq!(
            mid, 16,
            "SAH should separate the 16-leaf cluster from the 2 outliers"
        );

        // Degenerate identical centroids must fall back cleanly to median split.
        let same: Vec<Leaf> = (0..8).map(|_| make_leaf(5.0)).collect();
        assert_eq!(split(&mut items(&same)), 4);
        // And so for more than are tried one by one.
        let same: Vec<Leaf> = (0..100).map(|_| make_leaf(5.0)).collect();
        assert_eq!(split(&mut items(&same)), 50);
    }
}
