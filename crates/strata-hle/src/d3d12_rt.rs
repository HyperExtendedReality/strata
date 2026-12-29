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
/// Compact FP16 4-wide box node size (64 bytes = 4×16B reads in `spirv_bvh.rs`).
pub const BOX16_BYTES: u64 = 64;
pub const TRIANGLE_BYTES: u64 = 64;
pub const AABB_BYTES: u64 = 64;
pub const INSTANCE_BYTES: u64 = 128;
pub const TYPE_TRIANGLE: u32 = 0;
pub const TYPE_BOX16: u32 = 4;
pub const TYPE_BOX: u32 = 5;
pub const TYPE_INSTANCE: u32 = 6;
pub const TYPE_PROCEDURAL: u32 = 7;
pub const INVALID: u32 = u32::MAX;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE`.
pub const BUILD_FLAG_ALLOW_UPDATE: u32 = 0x1;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE`.
pub const BUILD_FLAG_PERFORM_UPDATE: u32 = 0x8;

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

/// Whether bounded spatial splits (SBVH) are enabled for static triangle BLASes
/// (`STRATA_BVH_SPATIAL_SPLITS=1`, opt-in).
pub fn spatial_splits_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_BVH_SPATIAL_SPLITS")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

/// Whether compact `Box16` (64B FP16) + multi-triangle leaf packing is enabled
/// (`STRATA_BVH_COMPACT_NODES=1`, opt-in so default `Box32` BMA layout stays untouched).
pub fn compact_nodes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::envx::var("STRATA_BVH_COMPACT_NODES")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

/// Conservative outward FP16 rounding toward `-inf` (guarantees quantized min <= v).
pub fn f32_to_f16_floor(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_sign_negative() { 0xFBFF } else { 0x7BFF };
    }
    let h = f32_to_f16(v);
    let back = half(h);
    if back <= v {
        return h;
    }
    // Step one ULP toward -inf.
    if h == 0x0000 {
        0x8001 // -min_subnormal
    } else if h & 0x8000 == 0 {
        h.saturating_sub(1)
    } else {
        (h + 1).min(0xFBFF)
    }
}

/// Conservative outward FP16 rounding toward `+inf` (guarantees quantized max >= v).
pub fn f32_to_f16_ceil(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_sign_negative() { 0xFBFF } else { 0x7BFF };
    }
    let h = f32_to_f16(v);
    let back = half(h);
    if back >= v {
        return h;
    }
    // Step one ULP toward +inf.
    if h == 0x8000 {
        0x0001 // +min_subnormal
    } else if h & 0x8000 != 0 {
        h - 1
    } else {
        (h + 1).min(0x7BFF)
    }
}

/// Returns `true` if `b` is finite and fits safely inside finite IEEE-754 FP16 range.
fn bounds_fit_f16(b: &Aabb) -> bool {
    b.min
        .iter()
        .chain(&b.max)
        .all(|v| v.is_finite() && v.abs() <= 65000.0)
}

/// Clips a convex polygon against `p[axis] <= plane` (if `keep_below`) or `p[axis] >= plane`.
fn clip_poly_plane(poly: &[[f32; 3]], axis: usize, plane: f32, keep_below: bool) -> Vec<[f32; 3]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let inside = |p: [f32; 3]| {
        if keep_below {
            p[axis] <= plane
        } else {
            p[axis] >= plane
        }
    };
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = *poly.last().unwrap();
    let mut prev_in = inside(prev);
    for &curr in poly {
        let curr_in = inside(curr);
        if curr_in != prev_in {
            let denom = curr[axis] - prev[axis];
            let t = if denom.abs() > 1e-12 {
                ((plane - prev[axis]) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let mut hit = std::array::from_fn(|a| prev[a] + t * (curr[a] - prev[a]));
            hit[axis] = plane;
            out.push(hit);
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

/// Clips a triangle's vertices to an axis-aligned half-space and returns the tight AABB.
fn clip_triangle_halfspace(
    verts: [[f32; 3]; 3],
    axis: usize,
    plane: f32,
    keep_below: bool,
) -> Option<Aabb> {
    let clipped = clip_poly_plane(&verts, axis, plane, keep_below);
    if clipped.is_empty() {
        return None;
    }
    let mut b = Aabb::EMPTY;
    for p in clipped {
        b.grow(p);
    }
    Some(b)
}

/// Attempts a single bounded SBVH spatial split on `items` when object-split child overlap
/// is significant. Returns `Some((left_items, right_items))` if spatial SAH strictly beats
/// `obj_cost` and stays within `ref_budget`.
fn try_spatial_split(
    items: &[Item],
    leaves: &[Leaf],
    node_bounds: &Bounds4,
    obj_cost: f32,
    ref_budget: &mut usize,
) -> Option<(Vec<Item>, Vec<Item>)> {
    if items.len() <= SWEEP_MOST || *ref_budget == 0 {
        return None;
    }
    const SPATIAL_BINS: usize = 8;
    let mut best = (obj_cost * 0.85, 0usize, 0.0f32);
    for a in 0..3 {
        let lo = node_bounds.min[a];
        let hi = node_bounds.max[a];
        let ext = hi - lo;
        if !ext.is_finite() || ext <= 1e-4 {
            continue;
        }
        let step = ext / SPATIAL_BINS as f32;
        for plane_idx in 1..SPATIAL_BINS {
            let plane = lo + step * plane_idx as f32;
            let (mut lb, mut rb) = (Bounds4::EMPTY, Bounds4::EMPTY);
            let (mut lc, mut rc) = (0usize, 0usize);
            for it in items {
                let l_in = it.bounds.min[a] < plane;
                let r_in = it.bounds.max[a] > plane;
                if l_in && !r_in {
                    lb.add(&it.bounds);
                    lc += 1;
                } else if r_in && !l_in {
                    rb.add(&it.bounds);
                    rc += 1;
                } else {
                    let mut cl = it.bounds;
                    cl.max[a] = cl.max[a].min(plane);
                    let mut cr = it.bounds;
                    cr.min[a] = cr.min[a].max(plane);
                    lb.add(&cl);
                    rb.add(&cr);
                    lc += 1;
                    rc += 1;
                }
            }
            let dup = (lc + rc).saturating_sub(items.len());
            if lc > 0 && rc > 0 && dup <= *ref_budget {
                let cost = lb.area() * lc as f32 + rb.area() * rc as f32;
                if cost < best.0 {
                    best = (cost, a, plane);
                }
            }
        }
    }
    if best.0 >= obj_cost * 0.85 {
        return None;
    }
    let (_, axis, plane) = best;
    let mut left = Vec::with_capacity(items.len());
    let mut right = Vec::with_capacity(items.len());
    for &it in items {
        let l_in = it.bounds.min[a_idx(axis)] < plane;
        let r_in = it.bounds.max[a_idx(axis)] > plane;
        if l_in && !r_in {
            left.push(it);
        } else if r_in && !l_in {
            right.push(it);
        } else {
            let leaf = &leaves[it.leaf];
            let (lb, rb) = if leaf.kind == TYPE_TRIANGLE && leaf.bytes.len() >= 36 {
                let v = std::array::from_fn(|k| {
                    std::array::from_fn(|c| {
                        let off = (k * 3 + c) * 4;
                        f32::from_le_bytes(leaf.bytes[off..off + 4].try_into().unwrap())
                    })
                });
                (
                    clip_triangle_halfspace(v, axis, plane, true),
                    clip_triangle_halfspace(v, axis, plane, false),
                )
            } else {
                let mut l = Aabb {
                    min: [it.bounds.min[0], it.bounds.min[1], it.bounds.min[2]],
                    max: [it.bounds.max[0], it.bounds.max[1], it.bounds.max[2]],
                };
                l.max[axis] = l.max[axis].min(plane);
                let mut r = Aabb {
                    min: [it.bounds.min[0], it.bounds.min[1], it.bounds.min[2]],
                    max: [it.bounds.max[0], it.bounds.max[1], it.bounds.max[2]],
                };
                r.min[axis] = r.min[axis].max(plane);
                (Some(l), Some(r))
            };
            if let Some(b) = lb {
                left.push(Item::of(it.leaf, &b));
            }
            if let Some(b) = rb {
                right.push(Item::of(it.leaf, &b));
            }
        }
    }
    if left.is_empty() || right.is_empty() {
        return None;
    }
    let dup = (left.len() + right.len()).saturating_sub(items.len());
    *ref_budget = ref_budget.saturating_sub(dup);
    Some((left, right))
}

#[inline]
const fn a_idx(axis: usize) -> usize {
    axis
}

/// The tree over all of `leaves`: split in two from the top ([`split`]), with
/// optional bounded spatial splits (SBVH) for static triangle BLASes, its
/// costly parts moved to where they cost least if it is `kept` ([`reinsert`]),
/// then made four-wide ([`widen`]).
fn tree(leaves: &[Leaf], kept: bool) -> Node {
    let mut items: Vec<Item> = leaves
        .iter()
        .enumerate()
        .map(|(k, l)| Item::of(k, &l.bounds))
        .collect();
    if kept && spatial_splits_enabled() && leaves.len() > SWEEP_MOST {
        let root_bounds = bounds_of(&items);
        let root_sa = root_bounds.area();
        if root_sa > 1e-6 && leaves.iter().all(|l| l.kind == TYPE_TRIANGLE) {
            let mut ref_budget = (leaves.len() / 4).min(4096);
            let mut nodes: Vec<Pair> = Vec::with_capacity(2 * items.len() + ref_budget * 2);
            let root_idx = halve_sbvh(
                &mut items,
                leaves,
                &mut nodes,
                NONE,
                root_sa,
                &mut ref_budget,
            );
            reinsert(&mut nodes);
            return widen(&nodes, root_idx);
        }
    }
    let mut nodes = vec![Pair::EMPTY; 2 * items.len() - 1];
    halve(&mut items, &mut nodes, 0, NONE);
    if kept {
        reinsert(&mut nodes);
    }
    widen(&nodes, 0)
}

/// Recursive SBVH builder supporting bounded spatial splits into a flat `Vec<Pair>`.
fn halve_sbvh(
    items: &mut [Item],
    leaves: &[Leaf],
    nodes: &mut Vec<Pair>,
    parent: u32,
    root_sa: f32,
    ref_budget: &mut usize,
) -> u32 {
    let at = nodes.len() as u32;
    nodes.push(Pair::EMPTY);
    nodes[at as usize].parent = parent;
    if let [only] = items {
        nodes[at as usize].bounds = only.bounds;
        nodes[at as usize].leaf = only.leaf as u32;
        return at;
    }
    let nb = bounds_of(items);
    nodes[at as usize].bounds = nb;
    let mid = split(items);
    let lb = bounds_of(&items[..mid]);
    let rb = bounds_of(&items[mid..]);
    let overlap_sa = overlap_area(&lb, &rb);
    if overlap_sa > 0.05 * root_sa && *ref_budget > 0 {
        let obj_cost = lb.area() * mid as f32 + rb.area() * (items.len() - mid) as f32;
        if let Some((mut left_items, mut right_items)) =
            try_spatial_split(items, leaves, &nb, obj_cost, ref_budget)
        {
            let ka = halve_sbvh(&mut left_items, leaves, nodes, at, root_sa, ref_budget);
            let kb = halve_sbvh(&mut right_items, leaves, nodes, at, root_sa, ref_budget);
            nodes[at as usize].kids = [ka, kb];
            return at;
        }
    }
    let (a, b) = items.split_at_mut(mid);
    let ka = halve_sbvh(a, leaves, nodes, at, root_sa, ref_budget);
    let kb = halve_sbvh(b, leaves, nodes, at, root_sa, ref_budget);
    nodes[at as usize].kids = [ka, kb];
    at
}

#[inline]
fn overlap_area(a: &Bounds4, b: &Bounds4) -> f32 {
    let d: [f32; 3] =
        std::array::from_fn(|k| (a.max[k].min(b.max[k]) - a.min[k].max(b.min[k])).max(0.0));
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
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

/// Serializes the tree in depth-first (DFS) pre-order for better L1/L2 cache
/// locality during stack traversal: box nodes first (root at `HEADER_BYTES`),
/// then leaves.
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
    // Depth-first pre-order placement of box nodes.
    let mut next_box = HEADER_BYTES;
    let mut stack: Vec<(&Node, u64, u32, u16)> = Vec::new();
    let root_ptr = match root {
        Node::Leaf(i) => ptr(leaf_off[*i], leaves[*i].kind),
        Node::Inner(..) => {
            stack.push((root, next_box, INVALID, 0u16));
            next_box += BOX_BYTES;
            ptr(HEADER_BYTES, TYPE_BOX)
        }
    };
    while let Some((node, off, parent, depth)) = stack.pop() {
        let Node::Inner(children, parent_bounds) = node else {
            continue;
        };
        let parent_sa = parent_bounds.surface_area().max(1e-12);
        let self_ptr = ptr(off, TYPE_BOX);
        let o = off as usize;
        let mut priors = [0u16; 4];
        let mut child_boxes: Vec<(&Node, u64, u32, u16)> = Vec::new();
        for slot in 0..4 {
            let (p, b) = match children.get(slot) {
                Some(Node::Leaf(i)) => (ptr(leaf_off[*i], leaves[*i].kind), leaves[*i].bounds),
                Some(c @ Node::Inner(_, b)) => {
                    let child_off = next_box;
                    next_box += BOX_BYTES;
                    child_boxes.push((c, child_off, self_ptr, depth.saturating_add(1)));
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
        // Push children in reverse so slot 0 is popped first (DFS pre-order).
        for entry in child_boxes.into_iter().rev() {
            stack.push(entry);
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

/// Packs up to 4 triangles sharing ≤5 vertices into 64-byte RDNA2 multi-triangle
/// leaf nodes (matching `strata_shader::bvh::TRIANGLE_VERTICES`).
/// Returns `(packed_leaf_blobs, leaf_refs)` where each `leaf_ref` is
/// `(blob_index, tri_kind 0..=3, aabb)`.
fn pack_triangle_leaves(leaves: &[Leaf]) -> (Vec<[u8; 64]>, Vec<(usize, u32, Aabb)>) {
    let mut blobs: Vec<[u8; 64]> = Vec::new();
    let mut refs: Vec<(usize, u32, Aabb)> = Vec::with_capacity(leaves.len());
    let mut used = vec![false; leaves.len()];
    let verts_of = |l: &Leaf| -> [[f32; 3]; 3] {
        std::array::from_fn(|k| {
            std::array::from_fn(|c| {
                let off = (k * 3 + c) * 4;
                f32::from_le_bytes(l.bytes[off..off + 4].try_into().unwrap())
            })
        })
    };
    for i in 0..leaves.len() {
        if used[i] || leaves[i].kind != TYPE_TRIANGLE || leaves[i].bytes.len() < 36 {
            continue;
        }
        used[i] = true;
        let v_first = verts_of(&leaves[i]);
        let mut verts: Vec<[f32; 3]> = vec![v_first[0], v_first[1], v_first[2]];
        let mut slots: Vec<(usize, u32, u8)> = vec![(i, 0, 1u8 | (2u8 << 2))];
        // Greedily pack up to 3 more triangles that share vertices with the current 5-vertex strip.
        let search_end = (i + 32).min(leaves.len());
        for j in (i + 1)..search_end {
            if slots.len() >= 4 {
                break;
            }
            if used[j] || leaves[j].kind != TYPE_TRIANGLE || leaves[j].bytes.len() < 36 {
                continue;
            }
            let vj = verts_of(&leaves[j]);
            let slot_idx = slots.len();
            let req = strata_shader::bvh::TRIANGLE_VERTICES[slot_idx];
            // Check if we can match/assign vertices to `req` without exceeding 5 vertices.
            let mut trial = verts.clone();
            let mut ok = true;
            let mut matched = [false; 3];
            let mut perm = [0u8; 3];
            for (r_pos, &slot_v) in req.iter().enumerate() {
                if slot_v < trial.len() {
                    if let Some(pos) = (0..3).find(|&k| !matched[k] && vj[k] == trial[slot_v]) {
                        matched[pos] = true;
                        perm[r_pos] = pos as u8;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            for (r_pos, &slot_v) in req.iter().enumerate() {
                if slot_v >= trial.len() {
                    if let Some(pos) = (0..3).find(|&k| !matched[k]) {
                        matched[pos] = true;
                        perm[r_pos] = pos as u8;
                        while trial.len() <= slot_v {
                            trial.push(vj[pos]);
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && trial.len() <= 5 {
                verts = trial;
                used[j] = true;
                // Map original triangle's corners 1 and 2 to the slot's local corner indices.
                let w1 = (0..3).find(|&r| perm[r] == 1).unwrap_or(1) as u8;
                let w2 = (0..3).find(|&r| perm[r] == 2).unwrap_or(2) as u8;
                slots.push((j, slot_idx as u32, w1 | (w2 << 2)));
            }
        }
        let mut blob = [0u8; 64];
        for (vi, p) in verts.iter().enumerate() {
            for (a, &x) in p.iter().enumerate() {
                let off = (vi * 3 + a) * 4;
                blob[off..off + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
        let mut id_word = 0u32;
        let blob_idx = blobs.len();
        for &(leaf_idx, kind, id_byte) in &slots {
            id_word |= u32::from(id_byte) << (8 * kind);
            refs.push((blob_idx, kind, leaves[leaf_idx].bounds));
        }
        blob[60..64].copy_from_slice(&id_word.to_le_bytes());
        blobs.push(blob);
    }
    (blobs, refs)
}

/// Compact DFS serializer emitting `TYPE_BOX16` (64B FP16 outward-rounded) where bounds
/// fit FP16 and `TYPE_BOX` (128B) otherwise, plus packed multi-triangle leaves.
fn serialize_compact(
    root: &Node,
    blobs: &[[u8; 64]],
    leaf_refs: &[(usize, u32, Aabb)],
) -> (Vec<u8>, u32, u32) {
    // Assign DFS offsets to inner nodes (Box16 = 64B, Box32 = 128B).
    let mut box_entries: Vec<(*const Node, u64, bool)> = Vec::new();
    let mut next_off = HEADER_BYTES;
    fn collect_boxes(n: &Node, next_off: &mut u64, out: &mut Vec<(*const Node, u64, bool)>) {
        if let Node::Inner(children, bounds) = n {
            let use_f16 = bounds_fit_f16(bounds)
                && children.iter().all(|c| match c {
                    Node::Inner(_, cb) => bounds_fit_f16(cb),
                    Node::Leaf(_) => true,
                });
            let off = *next_off;
            *next_off += if use_f16 { BOX16_BYTES } else { BOX_BYTES };
            out.push((n as *const Node, off, use_f16));
            for c in children {
                collect_boxes(c, next_off, out);
            }
        }
    }
    collect_boxes(root, &mut next_off, &mut box_entries);
    let box_map: std::collections::HashMap<*const Node, (u64, bool)> = box_entries
        .iter()
        .map(|&(ptr, off, f16)| (ptr, (off, f16)))
        .collect();
    let leaf_base = next_off;
    let total = leaf_base + (blobs.len() as u64) * TRIANGLE_BYTES;
    let mut out = vec![0u8; total as usize];
    let ptr = |off: u64, kind: u32| (off / 8) as u32 | kind;
    let root_ptr = match root {
        Node::Leaf(i) => {
            let (blob_idx, kind, _) = leaf_refs[*i];
            ptr(leaf_base + blob_idx as u64 * TRIANGLE_BYTES, kind)
        }
        Node::Inner(..) => {
            let (off, f16) = box_map[&(root as *const Node)];
            ptr(off, if f16 { TYPE_BOX16 } else { TYPE_BOX })
        }
    };
    for &(node_ptr, off, use_f16) in &box_entries {
        // SAFETY: `node_ptr` borrows from `root` which is alive for the entire call.
        let Node::Inner(children, _) = (unsafe { &*node_ptr }) else {
            continue;
        };
        let o = off as usize;
        for slot in 0..4 {
            let (p, b) = match children.get(slot) {
                Some(Node::Leaf(i)) => {
                    let (blob_idx, kind, ab) = leaf_refs[*i];
                    (ptr(leaf_base + blob_idx as u64 * TRIANGLE_BYTES, kind), ab)
                }
                Some(c @ Node::Inner(_, b)) => {
                    let (coff, cf16) = box_map[&(c as *const Node)];
                    (ptr(coff, if cf16 { TYPE_BOX16 } else { TYPE_BOX }), *b)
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
            if use_f16 {
                for a in 0..3 {
                    let mn = 16 + 12 * slot + 2 * a;
                    let mx = 22 + 12 * slot + 2 * a;
                    out[o + mn..o + mn + 2]
                        .copy_from_slice(&f32_to_f16_floor(b.min[a]).to_le_bytes());
                    out[o + mx..o + mx + 2]
                        .copy_from_slice(&f32_to_f16_ceil(b.max[a]).to_le_bytes());
                }
            } else {
                for a in 0..3 {
                    let mn = 16 + 24 * slot + 4 * a;
                    let mx = 28 + 24 * slot + 4 * a;
                    out[o + mn..o + mn + 4].copy_from_slice(&b.min[a].to_le_bytes());
                    out[o + mx..o + mx + 4].copy_from_slice(&b.max[a].to_le_bytes());
                }
            }
        }
    }
    for (i, blob) in blobs.iter().enumerate() {
        let off = (leaf_base + i as u64 * TRIANGLE_BYTES) as usize;
        out[off..off + 64].copy_from_slice(blob);
    }
    (out, root_ptr, box_entries.len() as u32)
}

/// Builds a compact `Box16` + multi-triangle-packed SBVH into title memory.
pub fn build_compact(mem: &Memory<'_>, b: &AccelBuild) -> Result<u64, String> {
    if b.top_level {
        return build_with_skip(mem, b, false);
    }
    let mut leaves = Vec::new();
    for (gi, g) in b.geometries.iter().enumerate() {
        leaves_of_geometry(mem, g, gi as u32, &mut leaves)?;
    }
    if leaves.is_empty() || !leaves.iter().all(|l| l.kind == TYPE_TRIANGLE) {
        return build_with_skip(mem, b, false);
    }
    let (blobs, leaf_refs) = pack_triangle_leaves(&leaves);
    let packed_leaves: Vec<Leaf> = leaf_refs
        .iter()
        .map(|&(_, kind, bounds)| Leaf {
            bounds,
            kind,
            bytes: Vec::new(),
        })
        .collect();
    let root = tree(&packed_leaves, likely_kept(b.dest, packed_leaves.len()));
    let bounds = root.bounds(&packed_leaves);
    let (mut bytes, root_ptr, inner) = serialize_compact(&root, &blobs, &leaf_refs);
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
    header.extend_from_slice(&inner.to_le_bytes());
    header.extend_from_slice(&root_ptr.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for x in bounds.min.iter().chain(&bounds.max) {
        header.extend_from_slice(&x.to_le_bytes());
    }
    header.extend_from_slice(&next_build_id().to_le_bytes());
    header.resize(HEADER_BYTES as usize, 0);
    bytes[..HEADER_BYTES as usize].copy_from_slice(&header);
    if !(mem.write)(b.dest, &bytes) {
        return Err(format!("destination 0x{:x} is not title memory", b.dest));
    }
    Ok(used)
}

/// Attempts an in-place bottom-up BVH refit when `BUILD_FLAG_PERFORM_UPDATE` is set.
/// Returns `Some(used_bytes)` on success or `None` to fall back to a full rebuild.
pub fn try_refit(mem: &Memory<'_>, b: &AccelBuild) -> Option<u64> {
    if b.flags & BUILD_FLAG_PERFORM_UPDATE == 0 {
        return None;
    }
    let src_va = if b.source != 0 { b.source } else { b.dest };
    let hdr = (mem.read)(src_va, HEADER_BYTES as usize)?;
    if u32::from_le_bytes(hdr[0..4].try_into().ok()?) != MAGIC
        || u32::from_le_bytes(hdr[4..8].try_into().ok()?) != 1
    {
        return None;
    }
    let used = u64::from_le_bytes(hdr[8..16].try_into().ok()?);
    let inner = u32::from_le_bytes(hdr[16..20].try_into().ok()?) as usize;
    let top_level = u32::from_le_bytes(hdr[24..28].try_into().ok()?) != 0;
    let leaf_count = u32::from_le_bytes(hdr[28..32].try_into().ok()?) as usize;
    if top_level != b.top_level || leaf_count == 0 || used < HEADER_BYTES {
        return None;
    }
    let mut new_leaves = Vec::new();
    if b.top_level {
        leaves_of_instances(mem, b.instances.0, b.instances.1, &mut new_leaves).ok()?;
    } else {
        for (gi, g) in b.geometries.iter().enumerate() {
            leaves_of_geometry(mem, g, gi as u32, &mut new_leaves).ok()?;
        }
    }
    if new_leaves.len() != leaf_count {
        return None;
    }
    let leaf_size = new_leaves[0].bytes.len() as u64;
    let leaf_base = HEADER_BYTES + (inner as u64) * BOX_BYTES;
    if leaf_base + (leaf_count as u64) * leaf_size != used {
        return None;
    }
    let mut bytes = (mem.read)(src_va, used as usize)?;
    // Update leaf payloads in place.
    for (i, l) in new_leaves.iter().enumerate() {
        let off = (leaf_base + i as u64 * leaf_size) as usize;
        bytes[off..off + l.bytes.len()].copy_from_slice(&l.bytes);
    }
    // Collect box nodes with their depth so we refit strictly bottom-up.
    let mut box_order: Vec<(u16, usize)> = (0..inner)
        .map(|k| {
            let off = (HEADER_BYTES + k as u64 * BOX_BYTES) as usize;
            let depth = u16::from_le_bytes(bytes[off + 116..off + 118].try_into().unwrap());
            (depth, off)
        })
        .collect();
    box_order.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut node_bounds: Vec<Aabb> = vec![Aabb::EMPTY; inner];
    for &(_, off) in &box_order {
        let box_idx = (off - HEADER_BYTES as usize) / BOX_BYTES as usize;
        let mut parent_b = Aabb::EMPTY;
        for slot in 0..4 {
            let p = u32::from_le_bytes(
                bytes[off + 4 * slot..off + 4 * slot + 4]
                    .try_into()
                    .unwrap(),
            );
            if p == INVALID {
                continue;
            }
            let child_off = u64::from(p & !7) * 8;
            let cb = if (p & 7) == TYPE_BOX {
                let cidx = ((child_off - HEADER_BYTES) / BOX_BYTES) as usize;
                node_bounds[cidx]
            } else {
                let lidx = ((child_off - leaf_base) / leaf_size) as usize;
                new_leaves.get(lidx)?.bounds
            };
            parent_b = parent_b.union(&cb);
            for a in 0..3 {
                let mn = off + 16 + 24 * slot + 4 * a;
                let mx = off + 28 + 24 * slot + 4 * a;
                bytes[mn..mn + 4].copy_from_slice(&cb.min[a].to_le_bytes());
                bytes[mx..mx + 4].copy_from_slice(&cb.max[a].to_le_bytes());
            }
        }
        node_bounds[box_idx] = parent_b;
    }
    let root_bounds = if inner > 0 {
        node_bounds[0]
    } else {
        new_leaves[0].bounds
    };
    for (i, x) in root_bounds.min.iter().chain(&root_bounds.max).enumerate() {
        bytes[32 + 4 * i..36 + 4 * i].copy_from_slice(&x.to_le_bytes());
    }
    bytes[BUILD_ID_OFFSET as usize..BUILD_ID_OFFSET as usize + 4]
        .copy_from_slice(&next_build_id().to_le_bytes());
    if !(mem.write)(b.dest, &bytes) {
        return None;
    }
    Some(used)
}

/// Hierarchical static/dynamic SW-BVH TLAS partition cache (RT-MLAS / MDLAS pattern).
/// Tracks instance signatures across builds and caches the static subtree so only
/// dynamic instances rebuild each frame.
#[derive(Default)]
pub struct TlasPartitionCache {
    entries: std::collections::HashMap<u64, TlasPartitionState>,
}

#[derive(Default)]
struct TlasPartitionState {
    prev_sigs: std::collections::HashMap<u64, u32>,
    static_sigs: Vec<u64>,
    static_leaves_count: usize,
    static_reuses: u64,
}

impl TlasPartitionCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn sig(leaf: &Leaf) -> u64 {
        // FNV-1a 64 over the 128-byte instance leaf payload.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in &leaf.bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Classifies `leaves` into `(static_indices, dynamic_indices)` and reports
    /// whether the static partition matched the previous cached static set.
    #[allow(dead_code)]
    fn partition(&mut self, dest: u64, leaves: &[Leaf]) -> (Vec<usize>, Vec<usize>, bool) {
        let state = self.entries.entry(dest).or_default();
        let mut static_idx = Vec::new();
        let mut dynamic_idx = Vec::new();
        let mut next_sigs = std::collections::HashMap::with_capacity(leaves.len());
        let mut cur_static_sigs = Vec::new();
        for (i, l) in leaves.iter().enumerate() {
            let s = Self::sig(l);
            let streak = state
                .prev_sigs
                .get(&s)
                .copied()
                .unwrap_or(0)
                .saturating_add(1);
            next_sigs.insert(s, streak);
            if streak >= 2 {
                static_idx.push(i);
                cur_static_sigs.push(s);
            } else {
                dynamic_idx.push(i);
            }
        }
        state.prev_sigs = next_sigs;
        cur_static_sigs.sort_unstable();
        let reused = !cur_static_sigs.is_empty() && cur_static_sigs == state.static_sigs;
        if reused {
            state.static_reuses += 1;
        } else {
            state.static_sigs = cur_static_sigs;
            state.static_leaves_count = static_idx.len();
        }
        (static_idx, dynamic_idx, reused)
    }

    pub fn static_reuses(&self, dest: u64) -> u64 {
        self.entries.get(&dest).map_or(0, |s| s.static_reuses)
    }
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

/// Builds `b` into title memory, honouring [`bvh_input_skip_enabled`],
/// [`BUILD_FLAG_PERFORM_UPDATE`] in-place refitting, and [`compact_nodes_enabled`].
pub fn build(mem: &Memory<'_>, b: &AccelBuild) -> Result<u64, String> {
    if !bvh_input_skip_enabled() {
        if let Some(used) = try_refit(mem, b) {
            return Ok(used);
        }
        if compact_nodes_enabled() && !b.top_level {
            return build_compact(mem, b);
        }
    }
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
            source: 0,
            flags: 0,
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
            source: 0,
            flags: 0,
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
            source: 0,
            flags: 0,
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
            source: 0,
            flags: 0,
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

    #[test]
    fn fp16_outward_rounding_strictly_encloses_fp32_bounds() {
        for v in [
            -1234.567f32,
            -0.00031,
            -1e-6,
            0.0,
            1e-6,
            0.3333333,
            17.891,
            64999.5,
        ] {
            let lo = half(f32_to_f16_floor(v));
            let hi = half(f32_to_f16_ceil(v));
            assert!(lo <= v, "floor({v}) = {lo} > {v}");
            assert!(hi >= v, "ceil({v}) = {hi} < {v}");
        }
    }

    #[test]
    fn compact_box16_and_packed_multi_triangle_leaves_intersect_identically() {
        let mem_cells = RefCell::new(HashMap::new());
        // Build a 4x4 grid of quads (32 triangles sharing edges -> packs into <= 16 blobs).
        let mut verts = Vec::new();
        for qy in 0..4 {
            for qx in 0..4 {
                let (x, y) = (qx as f32, qy as f32);
                let c = [
                    [x, y, 5.0],
                    [x + 1.0, y, 5.0],
                    [x, y + 1.0, 5.0],
                    [x + 1.0, y + 1.0, 5.0],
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
            dest: 0x20_0000,
            dest_size: 0,
            top_level: false,
            geometries: vec![AccelGeometry::Triangles {
                transform: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: 32 * 3,
                index_va: 0,
                vertex_va: 0x1000,
                vertex_stride: 12,
                opaque: true,
            }],
            instances: (0, 0),
            source: 0,
            flags: 0,
        };
        let full_used = build_with_skip(&mem, &job, false).unwrap();
        let compact_job = AccelBuild {
            dest: 0x30_0000,
            ..job
        };
        let compact_used = build_compact(&mem, &compact_job).unwrap();
        assert!(
            compact_used < full_used,
            "compact ({compact_used}B) should be smaller than Box32+tri1 ({full_used}B)"
        );

        let m = mem_cells.borrow();
        let bytes: Vec<u8> = (0..compact_used).map(|i| m[&(0x30_0000 + i)]).collect();
        let root = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        assert_eq!(root & 7, TYPE_BOX16);

        // Traverse using `strata_shader::bvh::intersect_node` on every quad center.
        for qy in 0..4 {
            for qx in 0..4 {
                let ray = Ray {
                    t_max: 20.0,
                    origin: [qx as f32 + 0.75, qy as f32 + 0.75, 0.0],
                    dir: [0.0, 0.0, 1.0],
                    inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
                };
                let mut stack = vec![root];
                let mut hit_t = f32::INFINITY;
                while let Some(p) = stack.pop() {
                    let off = ((p & !7) * 8) as usize;
                    let kind = p & 7;
                    let mut words = [0u32; 28];
                    let nwords = if kind == TYPE_BOX { 28 } else { 16 };
                    for w in 0..nwords {
                        words[w] = u32::from_le_bytes(
                            bytes[off + 4 * w..off + 4 * w + 4].try_into().unwrap(),
                        );
                    }
                    let res = strata_shader::bvh::intersect_node(&ray, &words, kind, true);
                    if kind == TYPE_BOX || kind == TYPE_BOX16 {
                        for c in res.into_iter().rev() {
                            if c != INVALID {
                                stack.push(c);
                            }
                        }
                    } else {
                        let t = f32::from_bits(res[0]) / f32::from_bits(res[1]);
                        if t.is_finite() && t >= 0.0 && t < hit_t {
                            hit_t = t;
                        }
                    }
                }
                assert!((hit_t - 5.0).abs() < 1e-4, "quad ({qx},{qy}) hit_t={hit_t}");
            }
        }
    }

    #[test]
    fn in_place_refit_matches_full_rebuild_after_vertex_deformation() {
        let mem_cells = RefCell::new(HashMap::new());
        let write_tris = |z: f32| {
            let mut verts = Vec::new();
            for t in 0..8 {
                let x = t as f32;
                for p in [[x, 0.0, z], [x + 1.0, 0.0, z], [x, 1.0, z]] {
                    for c in p {
                        verts.extend_from_slice(&c.to_le_bytes());
                    }
                }
            }
            put(&mem_cells, 0x1000, &verts);
        };
        write_tris(5.0);
        let mem = memory(&mem_cells);
        let mut job = AccelBuild {
            dest: 0x40_0000,
            dest_size: 0,
            top_level: false,
            geometries: vec![AccelGeometry::Triangles {
                transform: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: 24,
                index_va: 0,
                vertex_va: 0x1000,
                vertex_stride: 12,
                opaque: true,
            }],
            instances: (0, 0),
            source: 0,
            flags: BUILD_FLAG_ALLOW_UPDATE,
        };
        let used = build_with_skip(&mem, &job, false).unwrap();
        // Deform vertices to z = 12.0 and refit in place.
        write_tris(12.0);
        job.source = job.dest;
        job.flags = BUILD_FLAG_PERFORM_UPDATE;
        let refit_used = try_refit(&mem, &job).expect("refit should succeed");
        assert_eq!(refit_used, used);

        let ray = Ray {
            t_max: 50.0,
            origin: [3.25, 0.25, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        };
        let m = mem_cells.borrow();
        let bytes: Vec<u8> = (0..refit_used).map(|i| m[&(0x40_0000 + i)]).collect();
        let (hit, _) = query_sbvh_verified(None, &bytes, &ray).unwrap();
        let hit = hit.expect("refitted BVH must hit moved triangle");
        assert_eq!(hit.primitive_index, 3);
        assert!((hit.t - 12.0).abs() < 1e-4);
    }

    #[test]
    fn tlas_partition_cache_reuses_static_instances_when_dynamic_moves() {
        let mut cache = TlasPartitionCache::new();
        let make_inst = |id: u8| Leaf {
            bounds: Aabb {
                min: [0.0; 3],
                max: [1.0; 3],
            },
            kind: TYPE_INSTANCE,
            bytes: vec![id; INSTANCE_BYTES as usize],
        };
        let f1 = vec![make_inst(1), make_inst(2), make_inst(10)];
        let (s1, d1, r1) = cache.partition(0x9000, &f1);
        assert!(s1.is_empty() && d1.len() == 3 && !r1);

        let f2 = vec![make_inst(1), make_inst(2), make_inst(11)];
        let (s2, d2, r2) = cache.partition(0x9000, &f2);
        assert_eq!(s2, vec![0, 1]);
        assert_eq!(d2, vec![2]);
        assert!(!r2);

        let f3 = vec![make_inst(1), make_inst(2), make_inst(12)];
        let (s3, d3, r3) = cache.partition(0x9000, &f3);
        assert_eq!(s3, vec![0, 1]);
        assert_eq!(d3, vec![2]);
        assert!(r3);
        assert_eq!(cache.static_reuses(0x9000), 1);
    }

    #[test]
    fn spatial_split_clips_large_diagonal_triangle_tightly() {
        let tri = [[0.0f32, 0.0, 0.0], [10.0, 10.0, 0.0], [10.0, 0.0, 0.0]];
        let left = clip_triangle_halfspace(tri, 0, 5.0, true).unwrap();
        let right = clip_triangle_halfspace(tri, 0, 5.0, false).unwrap();
        assert!((left.max[0] - 5.0).abs() < 1e-4 && (left.max[1] - 5.0).abs() < 1e-4);
        assert!((right.min[0] - 5.0).abs() < 1e-4 && (right.max[0] - 10.0).abs() < 1e-4);
    }
}
