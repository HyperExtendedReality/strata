// A grid of the world around the camera and the light at every place in it: holographic cascades of
// radiance in three dimensions. No-API: BDA only, one entry a pass (`field_*.slang`, FIELD_PASS).
//
// The surfaces of the picture and those remembered from before are put in 32^3 cells of half a
// metre. Along each axis neighbouring slices are then joined to stretches of 2, 4, ... 32 cells, for
// every slope a stretch can have: what light leaves it either way and what passes through it. Going
// back down, each cell takes from every stretch beside it. So each place gets the light of all of the
// grid, walls between them counted, at a cost that does not know how many lamps there are.
//
// After "Holographic Radiance Cascades for 2D Global Illumination" (arXiv 2505.02041) and its
// extension to three dimensions with coarser slopes far off (radiance.sulka.net, MIT licence), with
// two changes: surfaces send light only the way they face, and a fourth channel counts what of a
// place's view the grid closes. The rest has the light of what lies beyond the grid.
//
// FIELD_PASS 0 = CLEAR, 1 = PICTURE, 2 = REMEMBERED, 3 = CELLS, 4 = LEAF, 5 = COARSEN, 6 = JOIN,
//            7 = TOP, 8 = BACK, 9 = FINER, 10 = LEAVE.

#include "light_field_common.slang"

struct FieldPush {
    uint64_t field;   // 0
    uint64_t trace;   // 8  : `light_trace.slang`'s store
    uint64_t store;   // 16 : the lit surfaces' (0 = none)
    uint64_t cams;    // 24 : the two cameras (0 = none)
    uint64_t cells;   // 32 : `ambient_fallback.slang`'s
    uint64_t tables;  // 40 : rules, then `splits` bytes on the pairs they name
    uint32_t splits;  // 48
    uint32_t slots;   // 52 : of a cascade tree
    uint32_t axis;    // 56
    uint32_t src;     // 60 : first slot of the level read (BACK: of the children)
    uint32_t dst;     // 64 : of the level written (BACK: of the parents)
    uint32_t src_u;   // 68 : cells across
    uint32_t dst_u;   // 72
    uint32_t src_cc;  // 76 : slots a slope
    uint32_t dst_cc;  // 80
    uint32_t rule;    // 84
    uint32_t rule2;   // 88
    uint32_t total;   // 92 : slots written
    float tan_x;      // 96
    float tan_y;      // 100
};

[[vk::push_constant]]
ConstantBuffer<FieldPush> pc;

struct Rule {
    uint start;
    uint count;
    float share;
    float cone;
};

struct Split {
    int4 of;
    float4 by;
};

Rule rule(uint i) { return ((Rule *)pc.tables)[i]; }
Split split(uint i) { return ((Split *)(pc.tables + uint64_t(pc.splits)))[i]; }

float *through() { return (float *)(pc.field + TREE_AT); }
// Skinny RGB9E5 packing (5ucyMBXUEK4): 4 bytes/direction for RGB + 8 bytes/slot for all 4 closures (28B vs 36B).
uint *light_rgb(uint which) {
    return (uint *)(pc.field + TREE_AT + uint64_t(pc.slots) * uint64_t(4u + 4u * which));
}
uint2 *closures() {
    return (uint2 *)(pc.field + TREE_AT + uint64_t(pc.slots) * 20ul);
}
uint *counts() { return (uint *)(pc.field + COUNTS_AT); }
float4 *cells() { return (float4 *)(pc.field + CELLS_AT); }

uint pack_rgb9e5(float3 rgb) {
    float3 c = float3(
        (isnan(rgb.x) || isinf(rgb.x)) ? 0.0 : clamp(rgb.x, 0.0, 65408.0),
        (isnan(rgb.y) || isinf(rgb.y)) ? 0.0 : clamp(rgb.y, 0.0, 65408.0),
        (isnan(rgb.z) || isinf(rgb.z)) ? 0.0 : clamp(rgb.z, 0.0, 65408.0)
    );
    float top = max(c.x, max(c.y, c.z));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 512.0 && e < 31) {
        e += 1;
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(c * scale + 0.5), uint3(511u, 511u, 511u));
    return m.x | (m.y << 9) | (m.z << 18) | (uint(e) << 27);
}

float3 unpack_rgb9e5(uint v) {
    float scale = exp2(float(v >> 27) - 24.0);
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}

float4 load_light(uint which, uint idx) {
    float3 rgb = unpack_rgb9e5(light_rgb(which)[idx]);
    uint2 cl = closures()[idx];
    uint word = (which < 2u) ? cl.x : cl.y;
    float w = ((which & 1u) == 0u) ? f16tof32(word & 0xffffu) : f16tof32(word >> 16);
    return float4(rgb, w);
}

void store_pair01(uint idx, float4 l0, float4 l1) {
    light_rgb(0u)[idx] = pack_rgb9e5(l0.xyz);
    light_rgb(1u)[idx] = pack_rgb9e5(l1.xyz);
    uint w0 = f32tof16(clamp(l0.w, 0.0, 65000.0));
    uint w1 = f32tof16(clamp(l1.w, 0.0, 65000.0));
    closures()[idx].x = w0 | (w1 << 16);
}

void store_pair23(uint idx, float4 l2, float4 l3) {
    light_rgb(2u)[idx] = pack_rgb9e5(l2.xyz);
    light_rgb(3u)[idx] = pack_rgb9e5(l3.xyz);
    uint w2 = f32tof16(clamp(l2.w, 0.0, 65000.0));
    uint w3 = f32tof16(clamp(l3.w, 0.0, 65000.0));
    closures()[idx].y = w2 | (w3 << 16);
}

uint cell_on(uint axis, uint s, uint u, uint v) {
    if (axis == 0u) {
        return (v * N + u) * N + s;
    }
    if (axis == 1u) {
        return (v * N + s) * N + u;
    }
    return (s * N + v) * N + u;
}

float mean_light() {
    float3 m = ((float4 *)pc.cells)[2304u].xyz;
    float l = dot(m, float3(0.2126, 0.7152, 0.0722));
    return l > 1e-6 && l < 1e6 ? l : 1e-6;
}

// Notes a surface; its light in 256ths of the mean around, so that night has as many steps as day.
void note(float3 view, float3 faces, float3 light) {
    int3 c = int3(floor(in_grid(pc.field, view)));
    if (any(c < 0) || any(c >= int(N)) || any(isnan(light)) || any(isnan(view))) {
        return;
    }
    uint i = ((uint(c.z) * N + uint(c.y)) * N + uint(c.x)) * 8u;
    uint3 l = uint3(clamp(light * (256.0 / mean_light()), 0.0, 262144.0));
    int3 n = int3(clamp(to_world(pc.field, faces), -1.0, 1.0) * 1024.0);
    InterlockedAdd(counts()[i], 1u);
    InterlockedAdd(counts()[i + 1u], l.x);
    InterlockedAdd(counts()[i + 2u], l.y);
    InterlockedAdd(counts()[i + 3u], l.z);
    InterlockedAdd(counts()[i + 4u], uint(n.x));
    InterlockedAdd(counts()[i + 5u], uint(n.y));
    InterlockedAdd(counts()[i + 6u], uint(n.z));
}

#if FIELD_PASS == 0
struct Camera {
    float4 at;
    float4 right;
    float4 up;
    float4 ahead;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x < CELLS_N * 8u) {
        counts()[at.x] = 0u;
    }
    if (at.x != 0u) {
        return;
    }
    // The grid's place: in the world where the camera is known, a whole number of cells from its
    // origin, so that a wall stays in its cells; a quarter of it behind the camera.
    Camera c;
    c.at = float4(0.0, 0.0, 0.0, 0.0);
    c.right = float4(1.0, 0.0, 0.0, 0.0);
    c.up = float4(0.0, 1.0, 0.0, 0.0);
    c.ahead = float4(0.0, 0.0, 1.0, 0.0);
    if (pc.cams != 0ul) {
        c = ((Camera *)pc.cams)[1];
    }
    float3 middle = c.at.xyz + c.ahead.xyz * (0.25 * float(N) * CELL);
    float3 first = floor(middle / CELL - 0.5 * float(N)) * CELL;
    float4 *h = (float4 *)pc.field;
    h[0] = float4(c.at.xyz - first, 0.0);
    h[1] = float4(c.right.xyz, 0.0);
    h[2] = float4(c.up.xyz, 0.0);
    h[3] = float4(c.ahead.xyz, 0.0);
}
#endif

#if FIELD_PASS == 1
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    // The pyramid's second level.
    const uint2 size = uint2(160u, 90u);
    if (at.x >= size.x * size.y) {
        return;
    }
    float4 *t = (float4 *)pc.trace;
    uint i = 57600u + 2u * (57600u + at.x);
    float4 a = t[i];
    if (a.w > 100.0) {
        return;
    }
    float2 uv = (float2(at.x % size.x, at.x / size.x) + 0.5) / float2(size);
    float3 v = float3((uv.x * 2.0 - 1.0) * pc.tan_x, (1.0 - uv.y * 2.0) * pc.tan_y, 1.0) * a.w;
    // A little into the surface: one on the border of two cells is always in the same.
    float3 faces = t[i + 1u].xyz;
    note(v - faces * (0.1 * CELL), faces, a.xyz);
}
#endif

#if FIELD_PASS == 2
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    // As SELECT lists them: place + weight, facing, light.
    if (pc.store == 0ul || at.x >= min(((uint *)pc.store)[0], 4096u)) {
        return;
    }
    uint e = 1u + 3u * 16384u + at.x * 3u;
    float4 *s = (float4 *)pc.store;
    note(s[e].xyz - s[e + 1u].xyz * (0.1 * CELL), s[e + 1u].xyz, s[e + 2u].xyz);
}
#endif

#if FIELD_PASS == 3
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= CELLS_N) {
        return;
    }
    uint i = at.x * 8u;
    uint many = counts()[i];
    float by = many > 0u ? rcp(float(many)) : 0.0;
    float3 light = float3(float(counts()[i + 1u]), float(counts()[i + 2u]), float(counts()[i + 3u]))
        * (by * mean_light() / 256.0);
    float3 n = float3(float(int(counts()[i + 4u])), float(int(counts()[i + 5u])), float(int(counts()[i + 6u])))
        * (by / 1024.0);
    cells()[2u * at.x] = float4(light, many > 0u ? 1.0 : 0.0);
    cells()[2u * at.x + 1u] = float4(n, 0.0);
    for (uint k = 0u; k < 4u; ++k) {
        ((float4 *)(pc.field + FIELD_AT))[4u * at.x + k] = float4(0.0, 0.0, 0.0, 0.0);
    }
}
#endif

#if FIELD_PASS == 4
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint c = at.x;
    if (c >= CELLS_N) {
        return;
    }
    uint i = cell_on(pc.axis, c / (N * N), (c / N) % N, c % N);
    float4 held = cells()[2u * i];
    float n = cells()[2u * i + 1u][pc.axis];
    // What the surface sends ahead and back; seen from behind it is as the mean of all.
    float3 mean = max(((float4 *)pc.cells)[2304u].xyz, float3(0.0, 0.0, 0.0)) * 0.5;
    float ahead = saturate(0.5 + 1.5 * n);
    float back = saturate(0.5 - 1.5 * n);
    through()[c] = 1.0 - held.w;
    store_pair01(c, float4(lerp(mean, held.xyz, ahead), 1.0) * held.w, float4(lerp(mean, held.xyz, back), 1.0) * held.w);
}
#endif

#if FIELD_PASS == 5
// A level with half the cells across and half the slopes.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint i = at.x;
    if (i >= pc.total) {
        return;
    }
    uint slope = i / pc.dst_cc;
    uint cell = i % pc.dst_cc;
    uint uu = pc.dst_u * pc.dst_u;
    uint s = cell / uu;
    uint rest = cell % uu;
    uint first = s * pc.src_u * pc.src_u + 2u * (rest / pc.dst_u) * pc.src_u + 2u * (rest % pc.dst_u);
    Rule r = rule(pc.rule + slope);
    float t = 0.0;
    float4 f = float4(0.0, 0.0, 0.0, 0.0);
    float4 b = f;
    for (uint k = 0u; k < r.count; ++k) {
        Split p = split(r.start + k);
        uint from = pc.src + uint(p.of.x) * pc.src_cc + first;
        for (uint q = 0u; q < 4u; ++q) {
            uint j = from + (q >> 1) * pc.src_u + (q & 1u);
            float w = 0.25 * p.by.x;
            t += w * through()[j];
            f += w * load_light(0u, j);
            b += w * load_light(1u, j);
        }
    }
    through()[pc.dst + i] = t;
    store_pair01(pc.dst + i, f, b);
}
#endif

#if FIELD_PASS == 6
// Two stretches end to end: P, then Q where P's slope leads.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint i = at.x;
    if (i >= pc.total) {
        return;
    }
    uint slope = i / pc.dst_cc;
    uint cell = i % pc.dst_cc;
    uint side = pc.dst_u;
    uint uu = side * side;
    uint s = cell / uu;
    int u = int((cell % uu) / side);
    int v = int((cell % uu) % side);
    Rule r = rule(pc.rule + slope);
    float t = 0.0;
    float4 f = float4(0.0, 0.0, 0.0, 0.0);
    float4 b = f;
    for (uint k = 0u; k < r.count; ++k) {
        Split p = split(r.start + k);
        uint at_p = pc.src + uint(p.of.x) * pc.src_cc + 2u * s * uu + uint(u) * side + uint(v);
        int uq = u + p.of.z;
        int vq = v + p.of.w;
        float4 fp = load_light(0u, at_p);
        float4 bp = load_light(1u, at_p);
        float tp = through()[at_p];
        float tq = 0.0;
        float4 fq = float4(0.0, 0.0, 0.0, 0.0);
        float4 bq = fq;
        bool in = uq >= 0 && uq < int(side) && vq >= 0 && vq < int(side);
        if (in) {
            uint at_q = pc.src + uint(p.of.y) * pc.src_cc + (2u * s + 1u) * uu + uint(uq) * side + uint(vq);
            tq = through()[at_q];
            fq = load_light(0u, at_q);
            bq = load_light(1u, at_q);
        }
        t += tp * tq;
        f += fq + tq * fp;
        // Past the grid's side P still stands where it is.
        b += bp + tp * bq;
    }
    through()[pc.dst + i] = t * r.share;
    store_pair01(pc.dst + i, f * r.share, b * r.share);
}
#endif

#if FIELD_PASS == 7
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x < pc.total) {
        store_pair23(pc.dst + at.x, float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0));
    }
}
#endif

#if FIELD_PASS == 8
// To each stretch: what comes to the one it is part of, and what its other part sends.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint i = at.x;
    if (i >= pc.total) {
        return;
    }
    uint slope = i / pc.src_cc;
    uint cell = i % pc.src_cc;
    uint side = pc.src_u;
    uint uu = side * side;
    uint s = cell / uu;
    int u = int((cell % uu) / side);
    int v = int((cell % uu) % side);
    bool second = (s & 1u) != 0u;
    Rule r = rule((second ? pc.rule2 : pc.rule) + slope);
    float4 ahead = float4(0.0, 0.0, 0.0, 0.0);
    float4 behind = ahead;
    for (uint k = 0u; k < r.count; ++k) {
        Split p = split(r.start + k);
        int u2 = second ? u - p.of.z : u + p.of.z;
        int v2 = second ? v - p.of.w : v + p.of.w;
        if (u2 < 0 || u2 >= int(side) || v2 < 0 || v2 >= int(side)) {
            // The other half is past the grid's side, where nothing is. What comes to this one from
            // beyond the whole does so still; of a whole that begins out there, as to the nearest.
            uint2 from = uint2(clamp(int2(second ? u2 : u, second ? v2 : v), int2(0, 0), int2(int(side) - 1, int(side) - 1)));
            uint alone = pc.dst + uint(p.of.x) * pc.dst_cc + (s >> 1) * uu + from.x * side + from.y;
            if (second) {
                ahead += p.by.x * load_light(2u, alone);
            } else {
                behind += p.by.x * load_light(3u, alone);
            }
            continue;
        }
        uint other = pc.src + uint(p.of.y) * pc.src_cc + (second ? s - 1u : s + 1u) * uu + uint(u2) * side + uint(v2);
        uint whole = pc.dst + uint(p.of.x) * pc.dst_cc + (s >> 1) * uu
            + uint(second ? u2 : u) * side + uint(second ? v2 : v);
        float t = through()[other];
        float4 a = load_light(2u, whole) * p.by.x;
        float4 b = load_light(3u, whole) * p.by.x;
        if (second) {
            ahead += a;
            behind += p.by.y * load_light(0u, other) + t * b;
        } else {
            ahead += p.by.y * load_light(1u, other) + t * a;
            behind += b;
        }
    }
    store_pair23(pc.src + i, ahead, behind);
}
#endif

#if FIELD_PASS == 9
// From a level of COARSEN's (`dst`) to the one it was made of.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint i = at.x;
    if (i >= pc.total) {
        return;
    }
    uint slope = i / pc.src_cc;
    uint cell = i % pc.src_cc;
    uint uu = pc.src_u * pc.src_u;
    uint s = cell / uu;
    uint rest = cell % uu;
    uint in = s * pc.dst_u * pc.dst_u + ((rest / pc.src_u) >> 1) * pc.dst_u + ((rest % pc.src_u) >> 1);
    Rule r = rule(pc.rule + slope);
    float4 a = float4(0.0, 0.0, 0.0, 0.0);
    float4 b = a;
    for (uint k = 0u; k < r.count; ++k) {
        Split p = split(r.start + k);
        uint j = pc.dst + uint(p.of.x) * pc.dst_cc + in;
        a += 0.25 * p.by.x * load_light(2u, j);
        b += 0.25 * p.by.x * load_light(3u, j);
    }
    store_pair23(pc.src + i, a, b);
}
#endif

#if FIELD_PASS == 10
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint c = at.x;
    if (c >= CELLS_N) {
        return;
    }
    uint i = 4u * cell_on(pc.axis, c / (N * N), (c / N) % N, c % N);
    const float by = 1.0 / 12.5663706;
    float4 ahead = load_light(2u, c) * by;
    float4 behind = load_light(3u, c) * by;
    float4 *f = (float4 *)(pc.field + FIELD_AT);
    f[i] += ahead + behind;
    // Over the cone of slopes around an axis a direction goes 0.83 along it.
    f[i + 1u + pc.axis] = 0.83 * (ahead - behind);
}
#endif
