// How open each pixel is to the light around it, and which way most of it comes from: circular
// occluder ray traced ambient occlusion. After CORTAO, Copyright (c) 2026 Daniel Isheden, MIT
// (THIRD_PARTY_NOTICES.md).
//
// The rays are bits, not traced by the card: each surface found near a pixel in the depth stands
// for a circle, and a table made once (`cortao_table`) says which of sixteen rays, spread as a
// matte surface sees, a circle that way and that wide stops. So it needs no ray tracing hardware,
// and what two surfaces both hide counts once. No-API: BDA only.
//
// Sixteen neighbouring pixels each look another way, always the same ones, and FILTER joins those
// on one surface: as good after one frame as after many, which counts at few frames a second.
//
// CORTAO_PASS 0 = DEPTHS : the depth and facing of each pixel in one word.
//             1 = LOOK   : the open rays of each pixel.
//             2 = FILTER : each pixel's with those around it on its surface.
//
// `store_addr` is its own store, `crease_radius` how far off something still hides light.

#include "ambient_common.slang"
#include "cortao_common.slang"

static const uint LOOKS = 8u;
static const uint RAYS = 16u;
static const float GOLDEN = 2.39996323;
// How much nearer together the places close by are.
static const float SKEW = 3.5;
// The most of the picture's height it looks across to a side.
static const float MOST_SEEN = 0.2;
// A surface seen at a slant is wider than it looks, by at most this.
static const float MOST_SLANT = 4.0;
static const float SKY = 900.0;
// How open what is finer than that is taken to be at least.
static const float FINE_OPEN = 0.7;

float2 slopes() {
    float ty = max(pc.tan_y, 1e-4);
    return float2(ty * float(pc.width) / max(float(pc.height), 1.0), ty);
}

// (All that is seen faces the eye: -z is the middle of the map.)
uint pack_seen(float z, float3 n, uint2 p) {
    float2 e = n.xy * rsqrt(max(8.0 - 8.0 * n.z, 1e-4)) + 0.5;
    float2 apart = float2(float((p.x ^ p.y) & 1u), float(p.y & 1u)) * 0.5 - 0.25;
    uint2 q = uint2(clamp(e * 32.0 + apart, 0.0, 31.0));
    return (asuint(z) & ~1023u) | q.x | (q.y << 5);
}

void sides(float3 n, out float3 a, out float3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float k = -1.0 / (s + n.z);
    float m = n.x * n.y * k;
    a = float3(1.0 + s * n.x * n.x * k, s * m, -s * n.x);
    b = float3(m, s + n.y * n.y * k, -n.y);
}

#if CORTAO_PASS == 0
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint2 s = looked_size();
    if (any(at.xy >= s)) {
        return;
    }
    float2 size = float2(pc.width, pc.height);
    float3 c = seen_point(int2(at.xy * 2u), size);
    words()[depth_at(at.xy)] = c.z > SKY ? 0u : pack_seen(c.z, facing_at(int2(at.xy * 2u), c, size), at.xy);
}
#endif

#if CORTAO_PASS == 1
static const float LOOK_INNER[8] = {
    0.00000000, 0.02627801, 0.08838835, 0.17970275,
    0.29730178, 0.43932916, 0.60444559, 0.79161514
};
static const float LOOK_OUTER[8] = {
    0.02627801, 0.08838835, 0.17970275, 0.29730178,
    0.43932916, 0.60444559, 0.79161514, 1.00000000
};
static const float LOOK_SHARE[8] = {
    0.02627801, 0.08439174, 0.15646270, 0.23684440,
    0.32345288, 0.41514378, 0.51117518, 0.61102002
};
static const float LOOK_LOG2_OUTER[8] = {
    -5.25000000, -3.50000000, -2.47631562, -1.75000000,
    -1.18662583, -0.72631562, -0.33712889, 0.00000000
};
static const float3 RAY_DIRS[16] = {
    float3(0.17677670, 0.00000000, 0.98425098),
    float3(-0.22577219, 0.20682582, 0.95197164),
    float3(0.03455805, -0.39377118, 0.91855865),
    float3(0.28457122, 0.37117276, 0.88388348),
    float3(-0.52222319, -0.09237393, 0.84779125),
    float3(0.49469539, -0.31468471, 0.81009259),
    float3(-0.16546593, 0.61552500, 0.77055175),
    float3(-0.31556147, -0.60759440, 0.72886899),
    float3(0.68464216, 0.25003022, 0.68465320),
    float3(-0.71225609, 0.29400896, 0.63737744),
    float3(0.34335450, -0.73372862, 0.58630197),
    float3(0.25373024, 0.80893199, 0.53033009),
    float3(-0.76474589, -0.44318588, 0.46770717),
    float3(0.89713398, -0.19723239, 0.39528471),
    float3(-0.54750691, 0.77877223, 0.30618622),
    float3(-0.12648677, -0.97608970, 0.17677670)
};

uint stopped(float3 d, float radius) {
    if (d.z <= -0.99) {
        return 0u;
    }
    float2 e = d.xy * rsqrt(8.0 * d.z + 8.0) + 0.5;
    uint2 q = uint2(clamp(e * float(TABLE_WAYS), 0.0, float(TABLE_WAYS) - 1.0));
    uint r = uint(clamp(radius * 0.70710678 * float(TABLE_SIZES), 0.0, float(TABLE_SIZES) - 1.0));
    uint i = (r * TABLE_WAYS + q.y) * TABLE_WAYS + q.x;
    return (words()[i >> 1] >> (16u * (i & 1u))) & 0xffffu;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint2 whole_size = looked_size();
    if (any(at.xy >= whole_size)) {
        return;
    }
    uint idx = at.y * whole_size.x + at.x;
    float2 size = float2(pc.width, pc.height);
    float3 p = seen_point(int2(at.xy * 2u), size);
    if (p.z > SKY) {
        words()[LOOKED_AT + pixels() + idx] = pack_open(1.0, float3(0.0, 0.0, -1.0));
        return;
    }
    float3 n = facing_at(int2(at.xy * 2u), p, size);
    // Each of sixteen neighbours its own turn, step and turn of the rays.
    uint2 t = at.xy & 3u;
    uint k = ((t.x & 1u) ^ (t.y & 1u)) * 8u + (t.y & 1u) * 4u + ((t.x ^ t.y) >> 1) * 2u + (t.y >> 1);
    float turn = (float(k) + 0.5) * (6.2831853 / 16.0);
    float apart = (float((k * 7u + 3u) & 15u) + 0.5) / 16.0;
    float rays_turn = (float((k * 11u + 5u) & 15u) + 0.5) * (6.2831853 / 16.0);

    float2 sl = slopes();
    float2 inv_sl = rcp(sl);
    float reach = min(pc.crease_radius, 2.0 * MOST_SEEN * sl.y * p.z);
    float reach2 = reach * reach;
    float far2 = dot(p, p);
    float3 eye = -p * rsqrt(far2);
    // The circle that hides as much as the ball of that radius, nearer and so wider.
    float circle = reach * sqrt(far2 / max(far2 - reach2, 1e-6));
    float3 from = p + n * (0.0015 * p.z);
    float3 right, up;
    sides(eye, right, up);
    // Half of them turn the other way round.
    right = (k & 1u) != 0u ? -right : right;
    float level = log2(circle / (sl.y * p.z) * 0.5 * size.y) - 5.0;

    float3 a, b;
    sides(n, a, b);
    float rs = sin(rays_turn);
    float rc = cos(rays_turn);
    float3 ta = rc * a + rs * b;
    float3 tb = rc * b - rs * a;

    uint hidden = 0u;
    float2 rot = float2(cos(turn), sin(turn));
    const float CG = -0.73736888;
    const float SG = 0.67549029;
    [unroll]
    for (uint i = 0u; i < LOOKS; ++i) {
        float inner = LOOK_INNER[i];
        float outer = LOOK_OUTER[i];
        // The share of the circle this place speaks for, as a radius.
        float share = LOOK_SHARE[i];
        float out_ = lerp(inner, outer, apart) * circle;
        float3 s = from + right * (rot.x * out_) + up * (rot.y * out_);
        rot = float2(rot.x * CG - rot.y * SG, rot.x * SG + rot.y * CG);
        if (s.z <= 1e-3) {
            continue;
        }
        float2 q = s.xy * (inv_sl * rcp(s.z));
        float2 uv = float2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y);
        if (any(uv < 0.0) || any(uv >= 1.0)) {
            continue;
        }
        // Neighbours look at the same far places: those are near in memory.
        uint l = uint(clamp(level + LOOK_LOG2_OUTER[i] + 0.5, 0.0, 4.0));
        uint2 px = (uint2(uv * size) >> (l + 1u)) << l;
        uint seen = words()[depth_at(px)];
        if (seen == 0u) {
            continue;
        }
        float3 d = place_of(px * 2u, depth_of(seen)) - from;
        float dd = dot(d, d);
        if (dd >= reach2 || dot(d, n) <= 0.0) {
            continue;
        }
        float by = rsqrt(max(dd, 1e-10));
        d *= by;
        float3 faces = faces_of(seen);
        float slant = rsqrt(max(dot(faces, eye), 1.0 / (MOST_SLANT * MOST_SLANT)));
        float radius = reach * share * slant * by;
        if (dot(faces, d) < 0.5) {
            // A radius into what it stands for, or a flat floor hid its own light.
            d = normalize(d - faces * (radius / max(1.0 - 0.5 * radius * radius, 1e-6)));
        } else {
            // Seen from behind.
            radius *= lerp(1.0, slant, 0.5);
        }
        hidden |= stopped(float3(dot(d, ta), dot(d, tb), dot(d, n)), radius);
    }
    float3 open_way = float3(0.0, 0.0, 0.0);
    [unroll]
    for (uint i = 0u; i < RAYS; ++i) {
        open_way += (hidden & (1u << i)) == 0u ? RAY_DIRS[i] : float3(0.0, 0.0, 0.0);
    }
    float3 bent = ta * open_way.x + tb * open_way.y + n * (open_way.z + 1e-4);
    words()[LOOKED_AT + pixels() + idx] = pack_open(1.0 - float(countbits(hidden)) / float(RAYS), normalize(bent));
}
#endif

#if CORTAO_PASS == 2
groupshared uint sh_depth[144];
groupshared uint sh_open[144];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint2 whole_size = looked_size();
    uint px_count = pixels();
    int2 tile0 = int2(gid.xy * 8u) - int2(2, 2);
    for (uint t = gi; t < 144u; t += 64u) {
        int2 q = tile0 + int2(int(t % 12u), int(t / 12u));
        bool in_b = q.x >= 0 && q.y >= 0 && q.x < int(whole_size.x) && q.y < int(whole_size.y);
        uint d = in_b ? words()[depth_at(uint2(q))] : 0u;
        sh_depth[t] = d;
        sh_open[t] = d != 0u ? words()[LOOKED_AT + px_count + uint(q.y) * whole_size.x + uint(q.x)] : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(at.xy >= whole_size)) {
        return;
    }
    uint idx = at.y * whole_size.x + at.x;
    uint center_t = (gtid.y + 2u) * 12u + (gtid.x + 2u);
    uint own = sh_depth[center_t];
    if (own == 0u) {
        words()[LOOKED_AT + idx] = pack_open(1.0, float3(0.0, 0.0, -1.0));
        return;
    }
    float2 size = float2(pc.width, pc.height);
    float3 p = place_of(at.xy * 2u, depth_of(own));
    float3 n = facing_at(int2(at.xy * 2u), p, size);
    float near_ = rcp(0.006 * p.z + 0.004);
    float side_ = rcp(0.03 * p.z + 0.02);
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    float whole = 0.0;
    float same = 0.0;
    // Five by five, the outer ones half: each of the sixteen turns counts alike.
    for (int y = -2; y <= 2; ++y) {
        float wy = abs(y) == 2 ? 0.5 : 1.0;
        uint row = uint(int(gtid.y) + 2 + y) * 12u;
        for (int x = -2; x <= 2; ++x) {
            uint t = row + uint(int(gtid.x) + 2 + x);
            uint there = sh_depth[t];
            if (there == 0u) {
                continue;
            }
            int2 q = int2(at.xy) + int2(x, y);
            float3 v = place_of(uint2(q) * 2u, depth_of(there)) - p;
            float off = dot(v, n) * near_;
            float turned = saturate(1.0 - dot(faces_of(there), n));
            float w = (abs(x) == 2 ? 0.5 : 1.0) * wy;
            float on = exp2(-off * off - 8.0 * turned);
            same += w * on;
            // A little of what is as deep, for where nothing is one surface.
            float deep = v.z * side_;
            w *= max(on, 0.3 * exp2(-deep * deep));
            float4 o = unpack_open(sh_open[t]);
            sum += w * float4(o.xyz * (o.w + 0.02), o.w);
            whole += w;
        }
    }
    float4 mine = unpack_open(sh_open[center_t]);
    bool found = whole > 1e-3 && dot(sum.xyz, sum.xyz) > 1e-8;
    float open = found ? sum.w / whole : mine.w;
    // Hair and leaves are finer than what is looked at: each strand hid the
    // next one's light, and heads were black. Light comes through them.
    float one = saturate(same / (0.7 * 16.0));
    open = lerp(max(open, FINE_OPEN), open, one * one);
    words()[LOOKED_AT + idx] = pack_open(open, found ? normalize(sum.xyz) : mine.xyz);
}
#endif
