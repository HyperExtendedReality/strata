//! The console's ray test of one node (`image_bvh_intersect_ray`,
//! `image_bvh64_intersect_ray`) as a SPIR-V helper function: no card but the
//! console's own family has the instruction, and Vulkan has no word for it.
//! [`crate::bvh::intersect_node`] is the same test on the CPU.
//!
//! It is a function of its own because it branches on the node's kind: a lane
//! at a triangle reads 64 bytes, not a box's 112, and a wave of one kind runs
//! one half only. The entry point gets no labels, so its phis stay right.
//!
//! Memory is read 16 bytes at a time (a node lies on 64), 7 reads for a box
//! node and 4 for a triangle; the test before this one read a box in 25.

use super::*;

const OP_FUNCTION_PARAMETER: u16 = 55;

/// Types of the module the function uses.
#[derive(Clone, Copy)]
pub(super) struct BvhTypes {
    pub bool_: u32,
    pub u32_: u32,
    pub u64_: u32,
    pub f32_: u32,
    pub v2f: u32,
    pub v3f: u32,
    pub uvec4: u32,
    pub ptr_block: u32,
    pub ptr_field: u32,
    pub glsl: u32,
}

/// The declared function, its type and its constants.
pub(super) struct BvhEmit {
    t: BvhTypes,
    pub function: u32,
    fn_type: u32,
    /// `u32` constants by value.
    u: HashMap<u32, u32>,
    /// `u64` constants by value.
    l: HashMap<u64, u32>,
    zero: u32,
    infinity: u32,
    minus_infinity: u32,
}

/// The kind of a node with 32-bit boxes (4: 16-bit ones).
const BOX32: u32 = 5;

impl BvhEmit {
    /// Declares the function's type and constants (before any function).
    pub(super) fn declare(w: &mut Writer, t: BvhTypes) -> Self {
        let mut constant = |ty: u32, words: &[u32]| {
            let id = w.id();
            let mut v = vec![ty, id];
            v.extend_from_slice(words);
            w.inst(OP_CONSTANT, &v);
            id
        };
        let u = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            0xff,
            0x3ff,
            i32::MAX as u32,
            u32::MAX,
        ]
        .into_iter()
        .map(|v| (v, constant(t.u32_, &[v])))
        .collect();
        let l = [3u64, 6, 8, 16, 32, 48, 64, 80, 96]
            .into_iter()
            .map(|v| (v, constant(t.u64_, &[v as u32, 0])))
            .collect();
        let mut f = |v: f32| constant(t.f32_, &[v.to_bits()]);
        let (zero, infinity, minus_infinity) = (f(0.0), f(f32::INFINITY), f(f32::NEG_INFINITY));
        let fn_type = w.id();
        w.inst(
            OP_TYPE_FUNCTION,
            &[
                fn_type, t.uvec4, t.u64_, t.u32_, t.u32_, t.f32_, t.v3f, t.v3f, t.v3f,
            ],
        );
        Self {
            t,
            function: w.id(),
            fn_type,
            u,
            l,
            zero,
            infinity,
            minus_infinity,
        }
    }

    /// The address and kind of the node `pointer` (low, high) names under
    /// descriptor words `desc`. A pointer past the descriptor's last node is
    /// given kind 7, which answers "no child" and reads nothing.
    pub(super) fn node(&self, w: &mut Writer, pointer: [u32; 2], desc: [u32; 4]) -> (u32, u32) {
        let t = self.t;
        let join = |w: &mut Writer, lo: u32, hi: u32| {
            let a = op(w, OP_U_CONVERT, t.u64_, &[lo]);
            let b = op(w, OP_U_CONVERT, t.u64_, &[hi]);
            let b = op(w, OP_SHIFT_LEFT_LOGICAL, t.u64_, &[b, self.l[&32]]);
            op(w, OP_BITWISE_OR, t.u64_, &[a, b])
        };
        let high = op(w, OP_BITWISE_AND, t.u32_, &[desc[1], self.u[&0xff]]);
        let base = join(w, desc[0], high);
        let base = op(w, OP_SHIFT_LEFT_LOGICAL, t.u64_, &[base, self.l[&8]]);
        let p = join(w, pointer[0], pointer[1]);
        let index = op(w, OP_SHIFT_RIGHT_LOGICAL, t.u64_, &[p, self.l[&3]]);
        let offset = op(w, OP_SHIFT_LEFT_LOGICAL, t.u64_, &[index, self.l[&6]]);
        let address = op(w, OP_I_ADD, t.u64_, &[base, offset]);
        let high = op(w, OP_BITWISE_AND, t.u32_, &[desc[3], self.u[&0x3ff]]);
        let last = join(w, desc[2], high);
        let past = op(w, OP_U_GREATER_THAN, t.bool_, &[index, last]);
        let kind = op(w, OP_BITWISE_AND, t.u32_, &[pointer[0], self.u[&7]]);
        let kind = op(w, OP_SELECT, t.u32_, &[past, self.u[&7], kind]);
        (address, kind)
    }

    /// The function's body, after the entry point's `OpFunctionEnd`.
    pub(super) fn function(&self, w: &mut Writer) {
        let t = self.t;
        w.inst(OP_FUNCTION, &[t.uvec4, self.function, 0, self.fn_type]);
        let [node, kind, word1, extent, origin, dir, inv] =
            [t.u64_, t.u32_, t.u32_, t.f32_, t.v3f, t.v3f, t.v3f].map(|ty| {
                let id = w.id();
                w.inst(OP_FUNCTION_PARAMETER, &[ty, id]);
                id
            });
        let [entry, boxes, leaf, triangle, none, after] = [0; 6].map(|_| w.id());
        let split = |w: &mut Writer, v: u32| -> [u32; 3] {
            [0, 1, 2].map(|k| op(w, OP_COMPOSITE_EXTRACT, t.f32_, &[v, k]))
        };
        w.inst(OP_LABEL, &[entry]);
        let [o, d, i] = [origin, dir, inv].map(|v| split(w, v));
        let pair = op(w, OP_BITWISE_AND, t.u32_, &[kind, self.u[&6]]);
        let is_box = op(w, OP_I_EQUAL, t.bool_, &[pair, self.u[&4]]);
        let is_triangle = op(w, OP_U_LESS_THAN, t.bool_, &[kind, self.u[&4]]);
        w.inst(OP_SELECTION_MERGE, &[after, 0]);
        w.inst(OP_BRANCH_CONDITIONAL, &[is_box, boxes, leaf]);

        w.inst(OP_LABEL, &[boxes]);
        self.boxes(w, node, kind, word1, extent, o, i);

        w.inst(OP_LABEL, &[leaf]);
        w.inst(OP_SELECTION_MERGE, &[none, 0]);
        w.inst(OP_BRANCH_CONDITIONAL, &[is_triangle, triangle, none]);
        w.inst(OP_LABEL, &[triangle]);
        self.triangle(w, node, kind, o, d, i);

        w.inst(OP_LABEL, &[none]);
        let n = self.u[&u32::MAX];
        let miss = op(w, OP_COMPOSITE_CONSTRUCT, t.uvec4, &[n, n, n, n]);
        w.inst(OP_RETURN_VALUE, &[miss]);
        w.inst(OP_LABEL, &[after]);
        w.inst(OP_UNREACHABLE, &[]);
        w.inst(OP_FUNCTION_END, &[]);
    }

    /// The 16 bytes of the node at byte `at`, as four dwords.
    fn read(&self, w: &mut Writer, node: u32, at: u64) -> [u32; 4] {
        let t = self.t;
        let a = match at {
            0 => node,
            _ => op(w, OP_I_ADD, t.u64_, &[node, self.l[&at]]),
        };
        let p = op(w, OP_CONVERT_U_TO_PTR, t.ptr_block, &[a]);
        let f = op(w, OP_ACCESS_CHAIN, t.ptr_field, &[p, self.u[&0]]);
        let v = op(w, OP_LOAD, t.uvec4, &[f, MEM_ALIGNED, 16]);
        [0, 1, 2, 3].map(|k| op(w, OP_COMPOSITE_EXTRACT, t.u32_, &[v, k]))
    }

    #[allow(clippy::too_many_arguments)]
    fn boxes(
        &self,
        w: &mut Writer,
        node: u32,
        kind: u32,
        word1: u32,
        extent: u32,
        o: [u32; 3],
        inv: [u32; 3],
    ) {
        let t = self.t;
        let children = self.read(w, node, 0);
        let near: Vec<u32> = [16, 32, 48]
            .into_iter()
            .flat_map(|at| self.read(w, node, at))
            .collect();
        let [wide, half, join] = [0; 3].map(|_| w.id());
        let is_wide = op(w, OP_I_EQUAL, t.bool_, &[kind, self.u[&BOX32]]);
        w.inst(OP_SELECTION_MERGE, &[join, 0]);
        w.inst(OP_BRANCH_CONDITIONAL, &[is_wide, wide, half]);
        w.inst(OP_LABEL, &[wide]);
        let mut dwords = near.clone();
        dwords.extend(
            [64, 80, 96]
                .into_iter()
                .flat_map(|at| self.read(w, node, at)),
        );
        let floats: Vec<u32> = dwords
            .iter()
            .map(|&d| op(w, OP_BITCAST, t.f32_, &[d]))
            .collect();
        w.inst(OP_BRANCH, &[join]);
        w.inst(OP_LABEL, &[half]);
        let mut halves = Vec::with_capacity(24);
        for &d in &near {
            let v = op(w, OP_EXT_INST, t.v2f, &[t.glsl, GLSL_UNPACK_HALF_2X16, d]);
            halves.extend([0, 1].map(|k| op(w, OP_COMPOSITE_EXTRACT, t.f32_, &[v, k])));
        }
        w.inst(OP_BRANCH, &[join]);
        w.inst(OP_LABEL, &[join]);
        let coords: Vec<u32> = floats
            .iter()
            .zip(&halves)
            .map(|(&f, &h)| op(w, OP_PHI, t.f32_, &[f, wide, h, half]))
            .collect();
        // The plane a ray meets first is known from its direction, so a box
        // turned inside out (how the title hides an instance) is left before
        // it is entered.
        let back = inv.map(|x| op(w, OP_F_ORD_LESS_THAN, t.bool_, &[x, self.zero]));
        let glsl =
            |w: &mut Writer, f: u32, a: u32, b: u32| op(w, OP_EXT_INST, t.f32_, &[t.glsl, f, a, b]);
        let mut found = [0; 4];
        let mut far = [0; 4];
        for n in 0..4 {
            let c = &coords[6 * n..6 * n + 6];
            let (mut enter, mut leave) = (0, 0);
            for a in 0..3 {
                let plane = |w: &mut Writer, x: u32, y: u32| {
                    let p = op(w, OP_SELECT, t.f32_, &[back[a], x, y]);
                    let p = op(w, OP_F_SUB, t.f32_, &[p, o[a]]);
                    op(w, OP_F_MUL, t.f32_, &[p, inv[a]])
                };
                let first = plane(w, c[3 + a], c[a]);
                let second = plane(w, c[a], c[3 + a]);
                // (0 times an infinite inverse is no number: the axis then
                // says nothing.)
                (enter, leave) = if a == 0 {
                    (first, second)
                } else {
                    (
                        glsl(w, GLSL_NMAX, enter, first),
                        glsl(w, GLSL_NMIN, leave, second),
                    )
                };
            }
            let from = glsl(w, GLSL_NMAX, enter, self.zero);
            let through = op(w, OP_F_ORD_GREATER_THAN_EQUAL, t.bool_, &[leave, from]);
            let before = op(w, OP_F_ORD_LESS_THAN_EQUAL, t.bool_, &[from, extent]);
            let there = op(
                w,
                OP_I_NOT_EQUAL,
                t.bool_,
                &[children[n], self.u[&u32::MAX]],
            );
            let hit = op(w, OP_LOGICAL_AND, t.bool_, &[through, before]);
            let hit = op(w, OP_LOGICAL_AND, t.bool_, &[hit, there]);
            found[n] = op(w, OP_SELECT, t.u32_, &[hit, children[n], self.u[&u32::MAX]]);
            far[n] = op(w, OP_SELECT, t.f32_, &[hit, from, self.infinity]);
        }
        // Bit 63 of the descriptor asks for the nearest first.
        let sort = op(
            w,
            OP_U_GREATER_THAN,
            t.bool_,
            &[word1, self.u[&(i32::MAX as u32)]],
        );
        for (a, b) in crate::bvh::SORT {
            let nearer = op(w, OP_F_ORD_LESS_THAN, t.bool_, &[far[b], far[a]]);
            let swap = op(w, OP_LOGICAL_AND, t.bool_, &[nearer, sort]);
            let pick =
                |w: &mut Writer, ty: u32, x: u32, y: u32| op(w, OP_SELECT, ty, &[swap, x, y]);
            (far[a], far[b]) = (
                pick(w, t.f32_, far[b], far[a]),
                pick(w, t.f32_, far[a], far[b]),
            );
            (found[a], found[b]) = (
                pick(w, t.u32_, found[b], found[a]),
                pick(w, t.u32_, found[a], found[b]),
            );
        }
        let r = op(w, OP_COMPOSITE_CONSTRUCT, t.uvec4, &found);
        w.inst(OP_RETURN_VALUE, &[r]);
    }

    fn triangle(
        &self,
        w: &mut Writer,
        node: u32,
        kind: u32,
        o: [u32; 3],
        d: [u32; 3],
        inv: [u32; 3],
    ) {
        let t = self.t;
        let dwords: Vec<u32> = [0, 16, 32, 48]
            .into_iter()
            .flat_map(|at| self.read(w, node, at))
            .collect();
        let is = [0, 1, 2].map(|k| op(w, OP_I_EQUAL, t.bool_, &[kind, self.u[&k]]));
        // The corners of triangle `kind`, from the ray's origin.
        let from: [[u32; 3]; 3] = std::array::from_fn(|n| {
            std::array::from_fn(|a| {
                let mut at =
                    [0, 1, 2, 3].map(|k| dwords[3 * crate::bvh::TRIANGLE_VERTICES[k][n] + a]);
                for k in (0..3).rev() {
                    if at[k] != at[k + 1] {
                        at[k] = op(w, OP_SELECT, t.u32_, &[is[k], at[k], at[k + 1]]);
                    }
                }
                let f = op(w, OP_BITCAST, t.f32_, &[at[0]]);
                op(w, OP_F_SUB, t.f32_, &[f, o[a]])
            })
        });
        // The ray's longest axis, then the other two in turning order.
        let size = d.map(|x| op(w, OP_EXT_INST, t.f32_, &[t.glsl, GLSL_FABS, x]));
        let ge = |w: &mut Writer, a: usize, b: usize| {
            op(w, OP_F_ORD_GREATER_THAN_EQUAL, t.bool_, &[size[a], size[b]])
        };
        let (xy, xz, yz) = (ge(w, 0, 1), ge(w, 0, 2), ge(w, 1, 2));
        let along_x = op(w, OP_LOGICAL_AND, t.bool_, &[xy, xz]);
        let not_xy = op(w, OP_LOGICAL_NOT, t.bool_, &[xy]);
        let along_y = op(w, OP_LOGICAL_AND, t.bool_, &[not_xy, yz]);
        let pick = |w: &mut Writer, q: [u32; 3], n: usize| {
            let rest = op(
                w,
                OP_SELECT,
                t.f32_,
                &[along_y, q[(1 + n) % 3], q[(2 + n) % 3]],
            );
            op(w, OP_SELECT, t.f32_, &[along_x, q[n % 3], rest])
        };
        let dz = pick(w, d, 0);
        let backwards = op(w, OP_F_ORD_LESS_THAN, t.bool_, &[dz, self.zero]);
        let turned = |w: &mut Writer, q: [u32; 3]| {
            let (x, y, z) = (pick(w, q, 1), pick(w, q, 2), pick(w, q, 0));
            let a = op(w, OP_SELECT, t.f32_, &[backwards, y, x]);
            let b = op(w, OP_SELECT, t.f32_, &[backwards, x, y]);
            [a, b, z]
        };
        let [dx, dy, _] = turned(w, d);
        let sz = pick(w, inv, 0);
        let mul = |w: &mut Writer, a: u32, b: u32| op(w, OP_F_MUL, t.f32_, &[a, b]);
        let (sx, sy) = (mul(w, dx, sz), mul(w, dy, sz));
        let [a, b, c] = from.map(|q| {
            let q = turned(w, q);
            let x = mul(w, sx, q[2]);
            let y = mul(w, sy, q[2]);
            [
                op(w, OP_F_SUB, t.f32_, &[q[0], x]),
                op(w, OP_F_SUB, t.f32_, &[q[1], y]),
                mul(w, sz, q[2]),
            ]
        });
        let cross = |w: &mut Writer, p: u32, q: u32, r: u32, s: u32| {
            let x = mul(w, p, q);
            let y = mul(w, r, s);
            op(w, OP_F_SUB, t.f32_, &[x, y])
        };
        let u = cross(w, c[0], b[1], c[1], b[0]);
        let v = cross(w, a[0], c[1], a[1], c[0]);
        let e = cross(w, b[0], a[1], b[1], a[0]);
        let any = |w: &mut Writer, code: u16| {
            let q = [u, v, e].map(|x| op(w, code, t.bool_, &[x, self.zero]));
            let r = op(w, OP_LOGICAL_OR, t.bool_, &[q[0], q[1]]);
            op(w, OP_LOGICAL_OR, t.bool_, &[r, q[2]])
        };
        let (minus, plus) = (any(w, OP_F_ORD_LESS_THAN), any(w, OP_F_ORD_GREATER_THAN));
        let outside = op(w, OP_LOGICAL_AND, t.bool_, &[minus, plus]);
        let ve = op(w, OP_F_ADD, t.f32_, &[v, e]);
        let det = op(w, OP_F_ADD, t.f32_, &[u, ve]);
        let (p, q, r) = (mul(w, u, a[2]), mul(w, v, b[2]), mul(w, e, c[2]));
        let pq = op(w, OP_F_ADD, t.f32_, &[p, q]);
        let dist = op(w, OP_F_ADD, t.f32_, &[pq, r]);
        // Ahead of the ray: distance and denominator have one sign.
        let test = |w: &mut Writer, code: u16, x: u32| op(w, code, t.bool_, &[x, self.zero]);
        let front = test(w, OP_F_ORD_GREATER_THAN, det);
        let front_at = test(w, OP_F_ORD_GREATER_THAN_EQUAL, dist);
        let behind = test(w, OP_F_ORD_LESS_THAN, det);
        let behind_at = test(w, OP_F_ORD_LESS_THAN_EQUAL, dist);
        let x = op(w, OP_LOGICAL_AND, t.bool_, &[front, front_at]);
        let y = op(w, OP_LOGICAL_AND, t.bool_, &[behind, behind_at]);
        let ahead = op(w, OP_LOGICAL_OR, t.bool_, &[x, y]);
        let inside = op(w, OP_LOGICAL_NOT, t.bool_, &[outside]);
        let hit = op(w, OP_LOGICAL_AND, t.bool_, &[inside, ahead]);
        let miss = op(
            w,
            OP_SELECT,
            t.f32_,
            &[behind, self.minus_infinity, self.infinity],
        );
        let dist = op(w, OP_SELECT, t.f32_, &[hit, dist, miss]);
        // The triangle's byte of the last dword names the corners the two
        // weights belong to.
        let shift = op(w, OP_SHIFT_LEFT_LOGICAL, t.u32_, &[kind, self.u[&3]]);
        let id = op(w, OP_SHIFT_RIGHT_LOGICAL, t.u32_, &[dwords[15], shift]);
        let weight = |w: &mut Writer, id: u32| {
            let n = op(w, OP_BITWISE_AND, t.u32_, &[id, self.u[&3]]);
            let first = op(w, OP_I_EQUAL, t.bool_, &[n, self.u[&0]]);
            let second = op(w, OP_I_EQUAL, t.bool_, &[n, self.u[&1]]);
            let rest = op(w, OP_SELECT, t.f32_, &[second, v, e]);
            op(w, OP_SELECT, t.f32_, &[first, u, rest])
        };
        let i = weight(w, id);
        let next = op(w, OP_SHIFT_RIGHT_LOGICAL, t.u32_, &[id, self.u[&2]]);
        let j = weight(w, next);
        let words = [dist, det, i, j].map(|f| op(w, OP_BITCAST, t.u32_, &[f]));
        let r = op(w, OP_COMPOSITE_CONSTRUCT, t.uvec4, &words);
        w.inst(OP_RETURN_VALUE, &[r]);
    }
}

fn op(w: &mut Writer, code: u16, ty: u32, args: &[u32]) -> u32 {
    let id = w.id();
    let mut v = Vec::with_capacity(args.len() + 2);
    v.extend([ty, id]);
    v.extend_from_slice(args);
    w.inst(code, &v);
    id
}
