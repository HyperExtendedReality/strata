// The ways the software light can look for what lights a point, in place of GATHER's
// (`ambient_fallback.slang`): cascades of radiance and beams. No-API: BDA only, one entry a pass
// (`light_*.slang` say which with LIGHT_PASS).
//
// Both find surfaces in a pyramid of the picture: at each level a texel holds a plane (its depth and
// facing) and the light it sends, so a ray is behind a surface where it crossed that plane and not
// where it merely passed before something far. What leaves the picture has the light of everything
// seen or remembered (FAR), which changes slowly from place to place and is made for few points.
// Nothing is drawn by lot: a picture is as good after one frame as after many, which counts at few
// frames a second.
//
// LIGHT_PASS 0 = FAR     : the light around, unoccluded, for 40x23 points.
//            1 = FINEST  : the pyramid's first level, 320x180, the light brought along with the camera.
//            2 = COARSER : each level from the one before.
//            3 = CASCADE : one cascade of rays, joined with the one beyond it.
//            4 = JOIN    : the nearest cascade into the points.
//            5 = BEAMS   : bundles of rays tested as one and split where they meet something.
//            6 = PROOF   : a thousand fine rays a point, to measure the others by.
//            7 = SPREAD  : FAR's light at each point, nothing looked for (`cortao.slang` finds what
//                          is near).
//
// `albedo_addr` is the trace's own store, `store_addr` the lit surfaces' (FAR), `src_addr` the two
// cameras (FINEST; 0 = none), `depth_slices` the level or cascade, `marks_addr` the grid of the world
// and the light in it (`light_field.slang`; 0 = none).

#include "ambient_common.slang"
#include "light_field_common.slang"

// The pyramid. The first level has a texel for each of the places KEEP reads.
static const uint LEVELS = 6u;
static const uint LX = 5u * CX;
static const uint LY = 5u * CY;
// Of the trace's store, in float4: the light KEEP left (w: the depth it was seen at), the pyramid
// (light + depth, then facing + the nearest depth around), FAR's points, the cascades' rays.
static const uint KEPT_AT = 0u;
static const uint PYRAMID_AT = LX * LY;
static const uint PYRAMID_TEXELS = 76820u;
static const uint FX = 40u;
static const uint FY = 23u;
static const uint FAR_AT = PYRAMID_AT + 2u * PYRAMID_TEXELS;
static const uint RAYS_AT = FAR_AT + FX * FY * 3u;
// Past this a depth is the sky's.
static const float SKY = 900.0;

uint2 level_size(uint l) {
    return uint2(LX + (1u << l) - 1u, LY + (1u << l) - 1u) >> l;
}

uint level_at(uint l) {
    static const uint at[LEVELS] = { 0u, 57600u, 72000u, 75600u, 76520u, 76760u };
    return at[min(l, LEVELS - 1u)];
}

float4 *kept() { return (float4 *)pc.albedo_addr; }

struct Texel {
    float3 light;
    float z;
    float3 faces;
    float nearest;
};

Texel texel(uint l, int2 q) {
    uint2 s = level_size(l);
    uint2 c = uint2(clamp(q, int2(0, 0), int2(s) - 1));
    uint i = PYRAMID_AT + 2u * (level_at(l) + c.y * s.x + c.x);
    float4 a = kept()[i];
    float4 b = kept()[i + 1u];
    Texel t;
    t.light = a.xyz;
    t.z = a.w;
    t.faces = b.xyz;
    t.nearest = b.w;
    return t;
}

float2 slopes() {
    float ty = max(pc.tan_y, 1e-4);
    return float2(ty * float(pc.width) / max(float(pc.height), 1.0), ty);
}

// Fast variants taking precomputed `sl = slopes()` and `inv_sl = rcp(sl)`.
float2 seen_at_sl(float3 v, float2 inv_sl) {
    float2 k = v.xy * (inv_sl * rcp(max(v.z, 1e-4)));
    return float2(0.5 + 0.5 * k.x, 0.5 - 0.5 * k.y);
}

float3 place_at_sl(float2 uv, float z, float2 sl) {
    return float3((uv.x * 2.0 - 1.0) * sl.x * z, (1.0 - uv.y * 2.0) * sl.y * z, z);
}

float plane_depth_sl(Texel t, float2 uv_of, float3 v, float2 sl) {
    float down = dot(v, t.faces);
    float s = dot(place_at_sl(uv_of, t.z, sl), t.faces) / (abs(down) > 1e-6 ? down : 1e-6);
    float z = v.z * s;
    return down < 0.0 && z > 0.7 * t.z && z < 1.4 * t.z ? z : t.z;
}

uint meets_sl(Texel t, float2 uv_of, float3 v, float along, float2 sl) {
    if (t.z > SKY) {
        return 0u;
    }
    float behind = v.z - plane_depth_sl(t, uv_of, v, sl);
    float thick = max(0.25, 0.06 * t.z) + abs(along);
    return behind > 0.0015 * v.z + 0.002 && behind < thick ? 1u : 0u;
}

// Where in the picture (0..1) a place in view space is.
float2 seen_at(float3 v) {
    float2 k = v.xy / (slopes() * max(v.z, 1e-4));
    return float2(0.5 + 0.5 * k.x, 0.5 - 0.5 * k.y);
}

// The place in view space `z` deep behind `uv`.
float3 place_at(float2 uv, float z) {
    return float3((uv.x * 2.0 - 1.0) * slopes().x * z, (1.0 - uv.y * 2.0) * slopes().y * z, z);
}

// How deep the plane through the texel's surface is along the line of sight through `v`.
float plane_depth(Texel t, float2 uv_of, float3 v) {
    float down = dot(v, t.faces);
    float s = dot(place_at(uv_of, t.z), t.faces) / (abs(down) > 1e-6 ? down : 1e-6);
    float z = v.z * s;
    // Edge on, or two surfaces in one texel: its own depth.
    return down < 0.0 && z > 0.7 * t.z && z < 1.4 * t.z ? z : t.z;
}

// What a ray meets at `v` (none: 0; a surface: 1; the back of one: 2). `along` is how much deeper
// the last step took it.
uint meets(Texel t, float2 uv_of, float3 v, float along) {
    if (t.z > SKY) {
        return 0u;
    }
    float behind = v.z - plane_depth(t, uv_of, v);
    float thick = max(0.25, 0.06 * t.z) + abs(along);
    return behind > 0.0015 * v.z + 0.002 && behind < thick ? 1u : 0u;
}

float2 centre_of(uint l, float2 uv) {
    float2 s = float2(level_size(l));
    // The levels cover whole texels of the first: the last ones reach past the picture.
    float2 whole = s * float(1u << l) / float2(LX, LY);
    return (clamp(floor(uv / whole * s), float2(0.0, 0.0), s - 1.0) + 0.5) / s * whole;
}

Texel texel_uv(uint l, float2 uv) {
    return texel(l, int2(floor(uv * float2(LX, LY) / float(1u << l))));
}

// FAR's light for a place: all of it, and its first moments about the mean.
struct FarLight {
    float3 all;
    float3 r;
    float3 g;
    float3 b;
    float3 along(float3 d) {
        float3 l = all + 2.0 * float3(dot(r, d), dot(g, d), dot(b, d));
        return clamp(l, 0.1 * all, 3.0 * all);
    }
};

FarLight far_at(float2 uv, float z) {
    float2 g = uv * float2(FX, FY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 r = float4(0.0, 0.0, 0.0, 0.0);
    float4 gr = r;
    float4 b = r;
    float sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(FX) - 1, int(FY) - 1));
        float2 quv = (float2(q) + 0.5) / float2(FX, FY);
        float qz = texel_uv(0u, quv).z;
        float w = ((k & 1) != 0 ? f.x : 1.0 - f.x) * ((k >> 1) != 0 ? f.y : 1.0 - f.y) + 1e-3;
        w /= 0.05 + abs(qz - z) / max(z, 1e-4);
        uint at = FAR_AT + (uint(q.y) * FX + uint(q.x)) * 3u;
        r += w * kept()[at];
        gr += w * kept()[at + 1u];
        b += w * kept()[at + 2u];
        sum += w;
    }
    float by = rcp(max(sum, 1e-6));
    FarLight o;
    o.all = max(float3(r.w, gr.w, b.w) * by, float3(0.0, 0.0, 0.0));
    o.r = r.xyz * by;
    o.g = gr.xyz * by;
    o.b = b.xyz * by;
    return o;
}

// The texel, place and facing of the point of a grid of `n` in the picture.
struct Point {
    float2 uv;
    float3 at;
    float3 faces;
    bool sky;
};

// The same of a cascade's: its grid is the pyramid's level above it.
Point node_of(uint c, uint2 i) {
    Texel t = texel(c + 1u, int2(i));
    Point p;
    p.uv = (float2(i) + 0.5) * float(2u << c) / float2(LX, LY);
    p.at = place_at(p.uv, t.z);
    p.sky = t.z > SKY;
    p.faces = t.faces;
    return p;
}

Point point_of(uint2 i, uint2 n) {
    Point p;
    float2 size = float2(pc.width, pc.height);
    int2 px = int2((float2(i) + 0.5) * size / float2(n));
    p.at = seen_point(px, size);
    p.uv = (float2(px) + 0.5) / size;
    p.sky = p.at.z > SKY;
    p.faces = facing_at(px, p.at, size);
    return p;
}

// The light around a point beyond what it looks for itself: where there is a grid of the world, what
// that has there, walls counted, and FAR's for the ways it leaves open.
FarLight around(Point p) {
    FarLight o = far_at(p.uv, p.at.z);
    if (pc.marks_addr == 0ul || p.sky) {
        return o;
    }
    // A cell off the surface: the one it is in is closed.
    float3 g = in_grid(pc.marks_addr, p.at + p.faces * CELL) - 0.5;
    float3 rim = min(g, float(N) - 1.0 - g);
    float inside = saturate(min(rim.x, min(rim.y, rim.z)) / 2.0);
    if (inside <= 0.0) {
        return o;
    }
    float4 *field = (float4 *)(pc.marks_addr + FIELD_AT);
    float4 *cells = (float4 *)(pc.marks_addr + CELLS_AT);
    int3 g0 = int3(floor(g));
    float3 f = g - float3(g0);
    float4 all = float4(0.0, 0.0, 0.0, 0.0);
    float4 mx = all;
    float4 my = all;
    float4 mz = all;
    float sum = 0.0;
    for (int k = 0; k < 8; ++k) {
        int3 on = int3(k & 1, (k >> 1) & 1, k >> 2);
        int3 q = clamp(g0 + on, int3(0, 0, 0), int3(int(N) - 1, int(N) - 1, int(N) - 1));
        uint i = (uint(q.z) * N + uint(q.y)) * N + uint(q.x);
        float3 b = lerp(1.0 - f, f, float3(on));
        // Of the free cells: in a wall it is dark, or lit from its other side.
        float w = b.x * b.y * b.z * (cells[2u * i].w > 0.0 ? 0.05 : 1.0) + 1e-5;
        all += w * field[4u * i];
        mx += w * field[4u * i + 1u];
        my += w * field[4u * i + 2u];
        mz += w * field[4u * i + 3u];
        sum += w;
    }
    float by = rcp(sum);
    all *= by;
    if (any(isnan(all))) {
        return o;
    }
    // The first moments, from the world's axes to the view's; of what is closed, the open ways' are
    // the other way.
    float4 *h = (float4 *)pc.marks_addr;
    float3 mr = float3(mx.x, my.x, mz.x) * by;
    float3 mg = float3(mx.y, my.y, mz.y) * by;
    float3 mb = float3(mx.z, my.z, mz.z) * by;
    float3 mc = float3(mx.w, my.w, mz.w) * by;
    float3x3 view = float3x3(h[1].xyz, h[2].xyz, h[3].xyz);
    float open = saturate(1.0 - all.w);
    float3 away = -mul(view, mc);
    FarLight w;
    w.all = all.xyz + open * o.all;
    w.r = mul(view, mr) + open * o.r + away * o.all.x;
    w.g = mul(view, mg) + open * o.g + away * o.all.y;
    w.b = mul(view, mb) + open * o.b + away * o.all.z;
    o.all = lerp(o.all, w.all, inside);
    o.r = lerp(o.r, w.r, inside);
    o.g = lerp(o.g, w.g, inside);
    o.b = lerp(o.b, w.b, inside);
    return o;
}

// The light of a surface met going along `d`; seen from behind, a share of the mean.
float3 sent_by(Texel t, float3 d) {
    float3 l = dot(t.faces, d) < 0.05
        ? t.light
        : max(kept_mean(), float3(0.0, 0.0, 0.0)) * SEEN_BEHIND;
    return bad3(l) ? float3(0.0, 0.0, 0.0) : max(l, float3(0.0, 0.0, 0.0));
}

float3 kept_mean() { return ((float4 *)pc.cells_addr)[CELLS].xyz; }

void leave_point(uint2 at, Around got) {
    float by = rcp(max(got.whole, 1e-6));
    float3 light = got.light * by;
    float3 toward = got.toward * by;
    if (bad3(light) || bad3(got.red + got.green + got.blue)) {
        light = float3(0.0, 0.0, 0.0);
        toward = light;
        got = {};
    }
    float4 *points = (float4 *)pc.points_addr;
    // The proof is left as it is; the others go through SMOOTH.
    uint at0 = (at.y * PX + at.x + (LIGHT_PASS == 6 ? 0u : PX * PY)) * 3u;
    points[at0] = float4(got.red * by - light.x * toward, light.x);
    points[at0 + 1u] = float4(got.green * by - light.y * toward, light.y);
    points[at0 + 2u] = float4(got.blue * by - light.z * toward, light.z);
}

#if LIGHT_PASS == 0
groupshared float4 sh_a[64];
groupshared float4 sh_b[64];
groupshared float4 sh_c[64];
groupshared float4 sh_d[64];

// A group a point: its threads share out the places, and add up what they found.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint gi : SV_GroupIndex) {
    float4 *cells = (float4 *)pc.cells_addr;
    float4 *store = (float4 *)pc.store_addr;
    float2 size = float2(max(pc.width, 1u), max(pc.height, 1u));
    uint2 i = uint2(group.x % FX, group.x / FX);
    float3 p = seen_point(int2((float2(i) + 0.5) * size / float2(FX, FY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    Around got = {};
    // As GATHER: first the picture's cells, then what it does not show.
    for (uint k = gi; k < CELLS; k += 64u) {
        float4 c = cells[CELLS + 1u + k];
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float away = rsqrt(dd + 0.25 * r2);
        float faces = c.z > SKY ? 1.0 : max(saturate(-dot(cells[FACING + k].xyz, d) * away), LEAST_FACING);
        got.add(abs(c.w) * 2.0 * faces * rcp(dd + r2), d * away, cells[k].xyz);
    }
    uint listed = pc.store_addr != 0ul ? min(((uint *)pc.store_addr)[0], LISTED) : 0u;
    for (uint k = gi; k < listed; k += 64u) {
        uint e = LISTED_AT + k * 3u;
        float4 c = store[e];
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float away = rsqrt(dd + 0.25 * r2);
        float faces = saturate(-dot(store[e + 1u].xyz, d) * away);
        got.add(c.w * 2.0 * faces * rcp(dd + r2), d * away, store[e + 2u].xyz);
    }
    uint lanes = WaveGetLaneCount();
    float4 sum_a = WaveActiveSum(float4(got.red, got.light.x));
    float4 sum_b = WaveActiveSum(float4(got.green, got.light.y));
    float4 sum_c = WaveActiveSum(float4(got.blue, got.light.z));
    float4 sum_d = WaveActiveSum(float4(got.toward, got.whole));
    if (lanes < 64u) {
        if (WaveIsFirstLane()) {
            uint w = gi / lanes;
            sh_a[w] = sum_a;
            sh_b[w] = sum_b;
            sh_c[w] = sum_c;
            sh_d[w] = sum_d;
        }
        GroupMemoryBarrierWithGroupSync();
        if (gi != 0u || i.y >= FY) {
            return;
        }
        sum_a = float4(0.0, 0.0, 0.0, 0.0);
        sum_b = float4(0.0, 0.0, 0.0, 0.0);
        sum_c = float4(0.0, 0.0, 0.0, 0.0);
        sum_d = float4(0.0, 0.0, 0.0, 0.0);
        uint waves = 64u / lanes;
        for (uint w = 0u; w < waves; ++w) {
            sum_a += sh_a[w];
            sum_b += sh_b[w];
            sum_c += sh_c[w];
            sum_d += sh_d[w];
        }
    } else if (gi != 0u || i.y >= FY) {
        return;
    }
    float by = rcp(max(sum_d.w, 1e-6));
    float4 r = sum_a * by;
    float4 g = sum_b * by;
    float4 b = sum_c * by;
    float3 toward = sum_d.xyz * by;
    uint o = FAR_AT + group.x * 3u;
    kept()[o] = float4(r.xyz - r.w * toward, r.w);
    kept()[o + 1u] = float4(g.xyz - g.w * toward, g.w);
    kept()[o + 2u] = float4(b.xyz - b.w * toward, b.w);
}
#endif

#if LIGHT_PASS == 1
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= LX || at.y >= LY) {
        return;
    }
    Point p = point_of(at.xy, uint2(LX, LY));
    float4 *cells = (float4 *)pc.cells_addr;
    uint2 from = at.xy;
    bool found = true;
    if (pc.src_addr != 0ul) {
        // The light is the last picture's: take it from where the place was in it.
        Cameras *cams = (Cameras *)pc.src_addr;
        Camera now = cams->now;
        Camera was = cams->before;
        float3 way = now.right.xyz * p.at.x + now.up.xyz * p.at.y + now.ahead.xyz * p.at.z;
        float3 d = p.sky ? way : now.at.xyz + way - was.at.xyz;
        float3 v = float3(dot(d, was.right.xyz), dot(d, was.up.xyz), dot(d, was.ahead.xyz));
        float2 uv = float2(0.5 + 0.5 * v.x / (v.z * was.right.w), 0.5 - 0.5 * v.y / (v.z * was.at.w));
        found = v.z > 1e-3 && all(uv >= 0.0) && all(uv < 1.0);
        if (found) {
            from = uint2(uv * float2(LX, LY));
            float then = kept()[KEPT_AT + from.y * LX + from.x].w;
            found = then <= 0.0 || (p.sky ? then > SKY : abs(then - v.z) < 0.1 * v.z + 0.1);
        }
    }
    float3 light = kept()[KEPT_AT + from.y * LX + from.x].xyz;
    if (!found) {
        // Not in it: as what is around it now.
        light = cells[(at.y / 5u) * CX + at.x / 5u].xyz;
    }
    if (bad3(light)) {
        light = float3(0.0, 0.0, 0.0);
    }
    uint o = PYRAMID_AT + 2u * (at.y * LX + at.x);
    kept()[o] = float4(light, p.at.z);
    // The nearest depth of its pixels.
    float2 apart = float2(pc.width, pc.height) / float2(LX, LY);
    float nearest = p.at.z;
    for (int k = 0; k < 4; ++k) {
        float2 q = (float2(at.xy) + float2(float(k & 1), float(k >> 1)) * 0.8 + 0.1) * apart;
        nearest = min(nearest, seen_point(int2(q), float2(pc.width, pc.height)).z);
    }
    kept()[o + 1u] = float4(p.faces, nearest);
}
#endif

#if LIGHT_PASS == 2
groupshared float sh_near[324];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint l = pc.depth_slices;
    uint2 size = level_size(l);
    int2 tile0 = int2(gid.xy * 16u) - int2(1, 1);
    for (uint idx = gi; idx < 324u; idx += 64u) {
        int2 q = tile0 + int2(int(idx % 18u), int(idx / 18u));
        sh_near[idx] = texel(l - 1u, q).nearest;
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(at.xy >= size)) {
        return;
    }
    Texel t[4];
    for (int k = 0; k < 4; ++k) {
        t[k] = texel(l - 1u, int2(at.xy) * 2 + int2(k & 1, k >> 1));
    }
    // The plane of the second nearest: one surface, not a mean of two.
    uint first = 0u;
    uint pick = 0u;
    for (uint k = 1u; k < 4u; ++k) {
        first = t[k].z < t[first].z ? k : first;
    }
    pick = first == 0u ? 1u : 0u;
    for (uint k = 0u; k < 4u; ++k) {
        pick = k != first && t[k].z < t[pick].z ? k : pick;
    }
    Texel p = t[pick];
    float2 apart = float(1u << (l - 1u)) / float2(LX, LY);
    float2 puv = (float2(at.xy * 2u + uint2(pick & 1u, pick >> 1)) + 0.5) * apart;
    float2 uv = (float2(at.xy) * 2.0 + 1.0) * apart;
    float3 light = float3(0.0, 0.0, 0.0);
    float3 faces = float3(0.0, 0.0, 0.0);
    float sum = 0.0;
    for (uint k = 0u; k < 4u; ++k) {
        // Those of that surface; a little of what is beside it, or its light would be lost.
        float w = abs(t[k].z - p.z) < 0.15 * p.z ? 1.0 : 0.1;
        light += w * t[k].light;
        faces += w * t[k].faces;
        sum += w;
    }
    // The nearest of all the texels a bundle on this one can touch.
    float nearest = 1.0e9;
    int base_y = int(gtid.y * 2u) + 1;
    int base_x = int(gtid.x * 2u) + 1;
    for (int y = -1; y <= 2; ++y) {
        uint row = uint(base_y + y) * 18u;
        for (int x = -1; x <= 2; ++x) {
            nearest = min(nearest, sh_near[row + uint(base_x + x)]);
        }
    }
    float z = p.z > SKY ? p.z : plane_depth(p, puv, place_at(uv, p.z));
    uint o = PYRAMID_AT + 2u * (level_at(l) + at.y * size.x + at.x);
    kept()[o] = float4(light / sum, z);
    kept()[o + 1u] = float4(normalize(faces + p.faces * 1e-3), nearest);
}
#endif

#if LIGHT_PASS == 3 || LIGHT_PASS == 4
static const float3 WAY4[16] = {
    float3(-0.46770717, -0.46770717, -0.75000000),
    float3(-0.38268344, -0.92387953, 0.00000000),
    float3(0.38268344, -0.92387953, 0.00000000),
    float3(0.46770717, -0.46770717, -0.75000000),
    float3(-0.92387953, -0.38268343, 0.00000000),
    float3(-0.46770717, -0.46770717, 0.75000000),
    float3(0.46770717, -0.46770717, 0.75000000),
    float3(0.92387953, -0.38268343, 0.00000000),
    float3(-0.92387953, 0.38268343, 0.00000000),
    float3(-0.46770717, 0.46770717, 0.75000000),
    float3(0.46770717, 0.46770717, 0.75000000),
    float3(0.92387953, 0.38268343, 0.00000000),
    float3(-0.46770717, 0.46770717, -0.75000000),
    float3(-0.38268344, 0.92387953, 0.00000000),
    float3(0.38268344, 0.92387953, 0.00000000),
    float3(0.46770717, 0.46770717, -0.75000000)
};

// Cascade c: 160x90 >> c points, 4x4 << 2c directions of the whole sphere, each ray a stretch four
// times as long as the one before. All have about as many rays.
static const uint CASCADES = 4u;

uint2 grid(uint c) { return uint2(PX + (1u << c) - 1u, PY + (1u << c) - 1u) >> c; }
uint side(uint c) { return 4u << c; }

uint rays_before(uint c) {
    static const uint at[CASCADES] = { 0u, 230400u, 460800u, 696320u };
    return at[min(c, CASCADES - 1u)];
}

// (A store through a pointer kept in a variable is left out by slangc 2024: `rays()[i] = ` is not.)
uint2 *rays() { return (uint2 *)(pc.albedo_addr + 16ul * uint64_t(RAYS_AT)); }

uint ray_at(uint c, uint2 p, uint2 d) {
    uint s = side(c);
    return rays_before(c) + (p.y * grid(c).x + p.x) * s * s + d.y * s + d.x;
}

float4 unpack_ray(uint2 v) {
    return float4(f16tof32(v.x & 0xffffu), f16tof32(v.x >> 16), f16tof32(v.y & 0xffffu), f16tof32(v.y >> 16));
}

uint2 pack_ray(float4 v) {
    v = min(v, float4(65000.0, 65000.0, 65000.0, 1.0));
    return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16));
}

// Every direction once, equal parts of the square equal parts of the sphere.
float3 way_of(uint2 d, uint s) {
    float2 q = (float2(d) + 0.5) / float(s) * 2.0 - 1.0;
    float far = 1.0 - (abs(q.x) + abs(q.y));
    float r = 1.0 - abs(far);
    float phi = r == 0.0 ? 0.0 : ((abs(q.y) - abs(q.x)) / r + 1.0) * 0.78539816;
    float k = r * sqrt(max(2.0 - r * r, 0.0));
    float2 xy = float2(cos(phi), sin(phi)) * k * float2(q.x < 0.0 ? -1.0 : 1.0, q.y < 0.0 ? -1.0 : 1.0);
    return float3(xy, (far < 0.0 ? -1.0 : 1.0) * (1.0 - r * r));
}
#endif

#if LIGHT_PASS == 3
static const uint STEPS = 6u;
static const float LEAST_UP = 0.08;

groupshared float4 sh_pt_at[4];
groupshared float4 sh_pt_face[4];
groupshared float sh_pt_uvy[4];
groupshared float4 sh_nb_face[16];
groupshared uint2 sh_nb_q[16];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    // One thread a ray: `at` counts directions within points, so a group's are neighbours.
    uint c = pc.depth_slices;
    uint s = side(c);
    uint2 g = grid(c);
    uint2 i = at.xy / s;
    uint2 di = at.xy % s;
    uint pt_count = (c == 0u) ? 4u : 1u;
    uint2 base_i = (gid.xy * 8u) / s;
    uint lp = (c == 0u) ? ((gtid.y >> 2) * 2u + (gtid.x >> 2)) : 0u;

    // Cooperatively load the workgroup's points (4 for c==0, 1 for c>=1) before any return.
    if (gi < pt_count) {
        uint2 pi = base_i + ((c == 0u) ? uint2(gi & 1u, gi >> 1) : uint2(0u, 0u));
        if (all(pi < g)) {
            Point pt = (c == 0u) ? point_of(pi, g) : node_of(c, pi);
            sh_pt_at[gi] = float4(pt.at, pt.sky ? 1.0 : 0.0);
            sh_pt_face[gi] = float4(pt.faces, pt.uv.x);
            sh_pt_uvy[gi] = pt.uv.y;
        } else {
            sh_pt_at[gi] = float4(0.0, 0.0, 0.0, 1.0);
            sh_pt_face[gi] = float4(0.0, 0.0, -1.0, 0.0);
            sh_pt_uvy[gi] = 0.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Cooperatively load coarse-cascade neighbors and precompute direction-independent weights.
    if (c + 1u < CASCADES && gi < pt_count * 4u) {
        uint p_idx = gi >> 2;
        uint k = gi & 3u;
        uint2 ng = grid(c + 1u);
        float3 p_at = sh_pt_at[p_idx].xyz;
        float3 p_faces = sh_pt_face[p_idx].xyz;
        float2 p_uv = float2(sh_pt_face[p_idx].w, sh_pt_uvy[p_idx]);
        float2 f = p_uv * float2(PX, PY) / float(2u << c) - 0.5;
        int2 f0 = int2(floor(f));
        f -= float2(f0);
        int2 q = clamp(f0 + int2(int(k & 1u), int(k >> 1)), int2(0, 0), int2(ng) - 1);
        Point n = node_of(c + 1u, uint2(q));
        float inv_off_scale = rcp(max(0.03 * p_at.z, 0.02));
        float w = ((k & 1u) != 0u ? f.x : 1.0 - f.x) * ((k >> 1) != 0u ? f.y : 1.0 - f.y) + 1e-3;
        float off = abs(dot(n.at - p_at, p_faces)) * inv_off_scale;
        w *= rcp(1.0 + off * off) * (n.sky ? 1e-4 : 1.0);
        sh_nb_face[gi] = float4(n.faces, w);
        sh_nb_q[gi] = uint2(q);
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(i >= g)) {
        return;
    }
    Point p;
    p.at = sh_pt_at[lp].xyz;
    p.sky = sh_pt_at[lp].w > 0.5;
    p.faces = sh_pt_face[lp].xyz;
    p.uv = float2(sh_pt_face[lp].w, sh_pt_uvy[lp]);
    float3 d = (c == 0u) ? WAY4[di.y * 4u + di.x] : way_of(di, s);
    uint to = ray_at(c, i, di);
    float up = dot(d, p.faces);
    // A direction stands for all around it: of one along the surface or under it, what is above.
    if (up < LEAST_UP) {
        d = normalize(d + p.faces * (LEAST_UP - up));
    }
    if (p.sky || up < -0.6) {
        // Into its own surface; no neighbour turns that far from it.
        rays()[to] = pack_ray(float4(0.0, 0.0, 0.0, 0.0));
        return;
    }
    // Two points' distance on the surface is what the first stretch is long.
    float2 sl = slopes();
    float2 inv_sl = rcp(sl);
    float unit = p.at.z * 2.0 * sl.y / float(PY) * 2.0;
    float t0 = c == 0u ? 0.0 : unit * float(1u << (2u * (c - 1u)));
    float t1 = unit * float(1u << (2u * c));
    if (c + 1u == CASCADES) {
        t1 *= 2.0;
    }
    float3 from = p.at + p.faces * (0.002 * p.at.z + 0.004);
    float3 light = float3(0.0, 0.0, 0.0);
    float open = 1.0;
    float before = from.z + d.z * t0;
    bool fast_steps = (pc.flags & FLAG_FAST_STEPS) != 0u;
    uint steps = fast_steps ? 4u : STEPS;
    float step_mul = fast_steps
        ? ((c + 1u == CASCADES) ? 1.68179283 : 1.41421356)
        : ((c + 1u == CASCADES) ? 1.41421356 : 1.25992105);
    float t_exp = t0 * step_mul;
    float inv_steps = rcp(float(steps));
    for (uint k = 0u; k < steps; ++k) {
        float x = (float(k) + 1.0) * inv_steps;
        float t = c == 0u ? t1 * x * x : t_exp;
        t_exp *= step_mul;
        float3 v = from + d * t;
        float2 uv = seen_at_sl(v, inv_sl);
        if (v.z < 0.05 || any(uv < 0.0) || any(uv >= 1.0)) {
            break;
        }
        uint l = c == 0u ? 0u : c - 1u;
        Texel m = texel_uv(l, uv);
        if (meets_sl(m, centre_of(l, uv), v, v.z - before, sl) != 0u) {
            light = sent_by(m, d);
            open = 0.0;
            break;
        }
        before = v.z;
    }
    if (open > 0.0) {
        // Its light, and how much of the direction meets nothing at all.
        float4 beyond = float4(0.0, 0.0, 0.0, 1.0);
        if (c + 1u < CASCADES) {
            beyond.w = 0.0;
            // The four points of the next cascade around this one, those of its surface most, each by
            // the four directions this one spans (preloaded into LDS).
            float sum = 0.0;
            uint base_nb = lp * 4u;
            for (uint k = 0u; k < 4u; ++k) {
                uint idx = base_nb + k;
                uint2 q = sh_nb_q[idx];
                float4 nf = sh_nb_face[idx];
                // What it looks at through its own surface it does not see.
                float w = nf.w * (saturate(dot(nf.xyz, d) * 4.0 + 0.5) + 1e-3);
                float4 l = float4(0.0, 0.0, 0.0, 0.0);
                for (uint j = 0u; j < 4u; ++j) {
                    l += unpack_ray(rays()[ray_at(c + 1u, q, di * 2u + uint2(j & 1u, j >> 1))]);
                }
                beyond += w * 0.25 * l;
                sum += w;
            }
            beyond /= max(sum, 1e-9);
        }
        light += beyond.xyz;
        open = beyond.w;
    }
    rays()[to] = pack_ray(float4(bad3(light) ? float3(0.0, 0.0, 0.0) : light, open));
}
#endif

#if LIGHT_PASS == 4

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) {
        return;
    }
    Point p = point_of(at.xy, uint2(PX, PY));
    Around got = {};
    if (!p.sky) {
        // The light around as this point has it, not as the farthest cascade's
        // few points do.
        FarLight far = around(p);
        [unroll]
        for (uint k = 0u; k < 16u; ++k) {
            uint2 di = uint2(k & 3u, k >> 2);
            float3 d = WAY4[k];
            // The part of the direction's width above the surface.
            float w = saturate(dot(d, p.faces) * 1.6 + 0.5);
            if (w > 0.0) {
                float4 l = unpack_ray(rays()[ray_at(0u, at.xy, di)]);
                got.add(w, d, l.xyz + l.w * far.along(d));
            }
        }
    }
    leave_point(at.xy, got);
}
#endif

#if LIGHT_PASS == 7
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) {
        return;
    }
    Point p = point_of(at.xy, uint2(PX, PY));
    FarLight far = far_at(p.uv, p.at.z);
    float4 *points = (float4 *)pc.points_addr;
    uint at0 = (at.y * PX + at.x) * 3u;
    points[at0] = float4(far.r, far.all.x);
    points[at0 + 1u] = float4(far.g, far.all.y);
    points[at0 + 2u] = float4(far.b, far.all.z);
}
#endif

#if LIGHT_PASS == 5
// Bundles a point sends over the half sphere it sees, and steps each goes. A bundle is eight rays, a
// bit each: two to a quarter of its width.
static const uint BEAMS = 16u;
static const uint STEPS = 9u;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) {
        return;
    }
    Point p = point_of(at.xy, uint2(PX, PY));
    Around got = {};
    if (p.sky) {
        leave_point(at.xy, got);
        return;
    }
    FarLight far = around(p);
    float3 side = normalize(abs(p.faces.x) < 0.7 ? cross(p.faces, float3(1.0, 0.0, 0.0)) : cross(p.faces, float3(0.0, 1.0, 0.0)));
    float3 over = cross(p.faces, side);
    float3 from = p.at + p.faces * (0.002 * p.at.z + 0.004);
    // Neighbouring points turn their bundles; SMOOTH joins them.
    float turn = (float(at.x & 1u) + 2.0 * float((at.x ^ at.y) & 1u) + 0.5) * 0.25;
    // Steps reach across the picture's height, each longer than the one before by the same factor.
    float sl_y = slopes().y;
    float across_scale = float(LY) * rcp(2.0 * sl_y);
    float reach = 1.6 * p.at.z * sl_y;
    float first = reach / 160.0;
    const float grows = 1.88597277;
    // A bundle's sine to its edge: sixteen fill the half sphere.
    const float wide = 0.35;
    float a0 = turn * 2.39996323;
    float2 rot = float2(cos(a0), sin(a0));
    const float CG = -0.73736888;
    const float SG = 0.67549029;
    for (uint b = 0u; b < BEAMS; ++b) {
        // Equal parts of the half sphere, on a spiral.
        float up = (float(b) + 0.5) / float(BEAMS);
        float r = sqrt(max(1.0 - up * up, 0.0));
        float3 d = p.faces * up + side * (r * rot.x) + over * (r * rot.y);
        rot = float2(rot.x * CG - rot.y * SG, rot.x * SG + rot.y * CG);
        float3 u = normalize(cross(d, abs(d.x) < 0.7 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0)));
        float3 w = cross(d, u);
        uint open = 0xffu;
        float t = first;
        float t_was = 0.0;
        for (uint k = 0u; k < STEPS && open != 0u; ++k) {
            float3 v = from + d * t;
            float width = wide * t;
            float2 uv = seen_at(v);
            if (v.z < 0.05 || any(uv < -0.1) || any(uv >= 1.1)) {
                break;
            }
            // Texels as wide as half the bundle.
            float across = width * rcp(v.z) * across_scale;
            uint l = uint(clamp(log2(max(across, 1.0)), 0.0, float(LEVELS - 2u)));
            // All of it before everything it could touch: no ray needs a look of its own.
            if (v.z + width >= texel_uv(l + 1u, uv).nearest) {
                for (uint q = 0u; q < 4u; ++q) {
                    uint its = 0x11u << q;
                    if ((open & its) == 0u) {
                        continue;
                    }
                    float2 o = float2((q & 1u) != 0u ? 1.0 : -1.0, (q & 2u) != 0u ? 1.0 : -1.0);
                    float3 mid = (u * o.x + w * o.y) * width;
                    float2 quv = seen_at(v + mid * 0.5);
                    if (any(quv < 0.0) || any(quv >= 1.0)) {
                        continue;
                    }
                    Texel m = texel_uv(l, quv);
                    float2 muv = centre_of(l, quv);
                    float along = d.z * (t - t_was);
                    uint met = 0u;
                    met |= meets(m, muv, v + mid * 0.3, along) != 0u ? 1u : 0u;
                    met |= meets(m, muv, v + mid * 0.7, along) != 0u ? 16u : 0u;
                    uint bits = (met << q) & open;
                    if (bits != 0u) {
                        open &= ~bits;
                        float3 way = normalize(d + (u * o.x + w * o.y) * (0.5 * wide));
                        got.add(float(countbits(bits)), way, sent_by(m, way));
                    }
                }
            }
            t_was = t;
            t *= grows;
        }
        if (open != 0u) {
            got.add(float(countbits(open)), d, far.along(d));
        }
    }
    leave_point(at.xy, got);
}
#endif

#if LIGHT_PASS == 6
// A part of a point's 1024 rays each time (`depth_slices`), summed in the points and left as the
// others leave them by the last.
static const uint PARTS = 16u;
static const uint RAYS = 64u;
static const uint STEPS = 96u;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) {
        return;
    }
    Point p = point_of(at.xy, uint2(PX, PY));
    Around got = {};
    float4 *points = (float4 *)pc.points_addr;
    uint o = (at.y * PX + at.x) * 3u;
    uint part = pc.depth_slices;
    // Sums: colour moments and light, `toward` and the count in the half SMOOTH writes.
    uint more = RAYS_AT + at.y * PX + at.x;
    if (part != 0u) {
        got.red = points[o].xyz;
        got.green = points[o + 1u].xyz;
        got.blue = points[o + 2u].xyz;
        got.light = float3(points[o].w, points[o + 1u].w, points[o + 2u].w);
        got.toward = kept()[more].xyz;
        got.whole = kept()[more].w;
    }
    if (!p.sky) {
        FarLight far = around(p);
        float3 side = normalize(abs(p.faces.x) < 0.7 ? cross(p.faces, float3(1.0, 0.0, 0.0)) : cross(p.faces, float3(0.0, 1.0, 0.0)));
        float3 over = cross(p.faces, side);
        float3 from = p.at + p.faces * (0.002 * p.at.z + 0.004);
        float reach = 3.0 * p.at.z * slopes().y;
        for (uint b = 0u; b < RAYS; ++b) {
            float i = float(b * PARTS + part);
            float up = (i + 0.5) / float(RAYS * PARTS);
            float a = i * 2.39996323;
            float r = sqrt(max(1.0 - up * up, 0.0));
            float3 d = p.faces * up + side * (r * cos(a)) + over * (r * sin(a));
            bool met = false;
            float before = from.z;
            for (uint k = 0u; k < STEPS; ++k) {
                float x = (float(k) + 1.0) / float(STEPS);
                float3 v = from + d * (reach * x * x);
                float2 uv = seen_at(v);
                if (v.z < 0.05 || any(uv < 0.0) || any(uv >= 1.0)) {
                    break;
                }
                Texel m = texel_uv(0u, uv);
                if (meets(m, centre_of(0u, uv), v, v.z - before) != 0u) {
                    got.add(1.0, d, sent_by(m, d));
                    met = true;
                    break;
                }
                before = v.z;
            }
            if (!met) {
                got.add(1.0, d, far.along(d));
            }
        }
    }
    if (part + 1u == PARTS) {
        leave_point(at.xy, got);
        return;
    }
    points[o] = float4(got.red, got.light.x);
    points[o + 1u] = float4(got.green, got.light.y);
    points[o + 2u] = float4(got.blue, got.light.z);
    kept()[more] = float4(got.toward, got.whole);
}
#endif
