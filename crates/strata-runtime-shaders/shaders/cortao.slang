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

        float reach = min(pc.crease_radius, 2.0 * MOST_SEEN * slopes().y * p.z);
    float far2 = dot(p, p);
    float3 eye = -p * rsqrt(far2);
    // The circle that hides as much as the ball of that radius, nearer and so wider.
    float circle = reach * sqrt(far2 / max(far2 - reach * reach, 1e-6));
    float3 from = p + n * (0.0015 * p.z);
    float3 right, up;
    sides(eye, right, up);
    // Half of them turn the other way round.
    right = (k & 1u) != 0u ? -right : right;
    float level = log2(circle / (slopes().y * p.z) * 0.5 * size.y) - 5.0;

    float3 a, b;
    sides(n, a, b);
    float rs = sin(rays_turn);
    float rc = cos(rays_turn);
    float3 ta = rc * a + rs * b;
    float3 tb = rc * b - rs * a;

    uint hidden = 0u;
    [unroll]
    for (uint i = 0u; i < LOOKS; ++i) {
        float inner = pow(float(i) / float(LOOKS), 0.5 * SKEW);
        float outer = pow(float(i + 1u) / float(LOOKS), 0.5 * SKEW);
        // The share of the circle this place speaks for, as a radius.
        float share = sqrt(outer * outer - inner * inner);
        float way = float(i) * GOLDEN + turn;
        float out_ = lerp(inner, outer, apart) * circle;
        float3 s = from + right * (cos(way) * out_) + up * (sin(way) * out_);
        if (s.z <= 1e-3) {
            continue;
        }
        float2 q = s.xy / (slopes() * s.z);
        float2 uv = float2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y);
        if (any(uv < 0.0) || any(uv >= 1.0)) {
            continue;
        }
        // Neighbours look at the same far places: those are near in memory.
        uint l = uint(clamp(level + log2(outer) + 0.5, 0.0, 4.0));
        uint2 px = (uint2(uv * size) >> (l + 1u)) << l;
        uint seen = words()[depth_at(px)];
        if (seen == 0u) {
            continue;
        }
        float3 d = place_of(px * 2u, depth_of(seen)) - from;
        float dd = dot(d, d);
        if (dd >= reach * reach || dot(d, n) <= 0.0) {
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
        float r = sqrt((float(i) + 0.5) / float(RAYS));
        float w = float(i) * GOLDEN;
        float3 ray = float3(cos(w) * r, sin(w) * r, sqrt(1.0 - r * r));
        open_way += (hidden & (1u << i)) == 0u ? ray : float3(0.0, 0.0, 0.0);
    }
    float3 bent = ta * open_way.x + tb * open_way.y + n * (open_way.z + 1e-4);
    words()[LOOKED_AT + pixels() + idx] = pack_open(1.0 - float(countbits(hidden)) / float(RAYS), normalize(bent));
}
#endif

#if CORTAO_PASS == 2
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint2 whole_size = looked_size();
    if (any(at.xy >= whole_size)) {
        return;
    }
    uint idx = at.y * whole_size.x + at.x;
    float2 size = float2(pc.width, pc.height);
    uint own = words()[depth_at(at.xy)];
    if (own == 0u) {
        words()[LOOKED_AT + idx] = pack_open(1.0, float3(0.0, 0.0, -1.0));
        return;
    }
    float3 p = place_of(at.xy * 2u, depth_of(own));
    float3 n = facing_at(int2(at.xy * 2u), p, size);
    float near_ = rcp(0.006 * p.z + 0.004);
    float side_ = rcp(0.03 * p.z + 0.02);
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    float whole = 0.0;
    float same = 0.0;
    // Five by five, the outer ones half: each of the sixteen turns counts alike.
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            int2 q = int2(at.xy) + int2(x, y);
            if (any(q < 0) || q.x >= int(whole_size.x) || q.y >= int(whole_size.y)) {
                continue;
            }
            uint there = words()[depth_at(uint2(q))];
            if (there == 0u) {
                continue;
            }
            float3 v = place_of(uint2(q) * 2u, depth_of(there)) - p;
            float off = dot(v, n) * near_;
            float turned = saturate(1.0 - dot(faces_of(there), n));
            float w = (abs(x) == 2 ? 0.5 : 1.0) * (abs(y) == 2 ? 0.5 : 1.0);
            float on = exp2(-off * off - 8.0 * turned);
            same += w * on;
            // A little of what is as deep, for where nothing is one surface.
            float deep = v.z * side_;
            w *= max(on, 0.3 * exp2(-deep * deep));
            float4 o = unpack_open(words()[LOOKED_AT + pixels() + uint(q.y) * whole_size.x + uint(q.x)]);
            sum += w * float4(o.xyz * (o.w + 0.02), o.w);
            whole += w;
        }
    }
    float4 mine = unpack_open(words()[LOOKED_AT + pixels() + idx]);
    bool found = whole > 1e-3 && dot(sum.xyz, sum.xyz) > 1e-8;
    float open = found ? sum.w / whole : mine.w;
    // Hair and leaves are finer than what is looked at: each strand hid the
    // next one's light, and heads were black. Light comes through them.
    float one = saturate(same / (0.7 * 16.0));
    open = lerp(max(open, FINE_OPEN), open, one * one);
    words()[LOOKED_AT + idx] = pack_open(open, found ? normalize(sum.xyz) : mine.xyz);
}
#endif
