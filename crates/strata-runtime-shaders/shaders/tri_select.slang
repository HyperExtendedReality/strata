// The rasteriser's first half in software (`STRATA_VIRTUAL_GEOMETRY`): after a meshlet's triangles
// are worked out and before the card draws them, each is looked at as the card would, and those that
// can touch no pixel are taken out. Small ones are rasterised here, pixel centre by pixel centre.
// What is left keeps its order and is moved together (`tri_gather.slang`), so the picture is the same
// bit for bit and the card reads a shorter list: over gaps left in place it still went one by one.
//
// In place of a meshlet's triangles, three indices each, this leaves those that stay, a word each: the
// corners' places in the meshlet, a byte each. How many goes behind both lists, side by side for all
// the meshlets, as every one adds up those before it.
//
// One group a meshlet. No-API: addresses only. Where in doubt a triangle stays: the card rounds
// corners to 1/256 of a pixel, and SLACK is more than that and the arithmetic's own error.

struct TriSelectPush {
    // The expansion's words (vertices, indices: see geometry.rs), written by the GPU; 0: the two below.
    uint64_t words_addr;
    uint64_t vertices_addr;
    uint64_t indices_addr;
    // Triangles looked at and left, two u32s; 0: not counted.
    uint64_t counts_addr;
    // The viewport: x, y, width, height (the height may be negative).
    float4 view;
    uint stride;
    uint triangles;
    // 1: those turning one way in the picture are not drawn, 2: the other way, 4: depth is not clipped.
    uint flags;
    // A meshlet's, in a row: those of group n start at n times this. At most MOST.
    uint vertices;
    // The meshlets there are, written by the GPU; 0: `groups`.
    uint64_t groups_addr;
    uint groups;
    uint pad;
    // Optional Hi-Z depth pyramid for conservative occlusion culling (0 = disabled).
    uint64_t hiz_addr;
    uint hiz_width;
    uint hiz_height;
    uint hiz_mips;
    uint hiz_flags; // bit 0 = reversed-Z (near=1, far=0)
};

[[vk::push_constant]]
ConstantBuffer<TriSelectPush> pc;

static const float SLACK = 0.0125;
// Pixel centres a side up to which a triangle is rasterised here. One whose box holds more nearly
// always covers one, and looking cost more than the few empty ones saved (8 a side: twice the time).
static const int SMALL = 2;

// Whether any pixel centre from `a` to `b` is in the triangle, its edges moved out by the slack.
bool covers(float2 p0, float2 p1, float2 p2, int2 a, int2 b, float turns) {
    float2 e0 = (p1 - p0) * turns;
    float2 e1 = (p2 - p1) * turns;
    float2 e2 = (p0 - p2) * turns;
    float3 dx = float3(-e0.y, -e1.y, -e2.y);
    float3 dy = float3(e0.x, e1.x, e2.x);
    float2 c = float2(a) + 0.5;
    float3 e = float3(e0.x * (c.y - p0.y) - e0.y * (c.x - p0.x), e1.x * (c.y - p1.y) - e1.y * (c.x - p1.x),
        e2.x * (c.y - p2.y) - e2.y * (c.x - p2.x)) + SLACK * (abs(dx) + abs(dy)) + 1e-4;
    bool right = b.x > a.x;
    bool down = b.y > a.y;
    return all(e >= 0.0) || (right && all(e + dx >= 0.0)) || (down && all(e + dy >= 0.0))
        || (right && down && all(e + dx + dy >= 0.0));
}

static const uint MOST = 256;
// Which planes a corner is behind, by far more than rounding (x, y and z, two bits each), whether it
// is no number to work with, and whether it is too near the eye's plane to have a place.
static const uint BEHIND_XY = 15u;
static const uint BEHIND_Z = 48u;
static const uint ODD = 64u;
static const uint NEAR = 128u;

struct Corner {
    float2 at;
    float z;
    uint sides;
};
groupshared Corner corners[MOST];
groupshared uint packed[MOST];
// Which triangles stay, a bit each.
groupshared uint stays[MOST / 32];

Corner corner(float4 v) {
    Corner c;
    c.at = float2(0.0);
    c.z = 0.0;
    c.sides = 0u;
    // Written so that a NaN is odd.
    if (!all(abs(v) < 1e18)) {
        c.sides = ODD;
        return c;
    }
    float far = abs(v.w) * 1e-4 + 1e-6;
    c.sides = (v.x > v.w + far ? 1u : 0u) | (v.x < -v.w - far ? 2u : 0u) | (v.y > v.w + far ? 4u : 0u)
        | (v.y < -v.w - far ? 8u : 0u) | (v.z > v.w + far ? 16u : 0u) | (v.z < -far ? 32u : 0u);
    if (v.w < 1e-5) {
        c.sides |= NEAR;
        return c;
    }
    float2 half_ = pc.view.zw * 0.5;
    c.at = v.xy / v.w * half_ + pc.view.xy + half_;
    c.z = v.z / v.w;
    return c;
}

bool hiz_occluded(float2 lo, float2 hi, float z0, float z1, float z2) {
    if (pc.hiz_addr == 0ul || pc.hiz_width == 0u || pc.hiz_height == 0u || pc.hiz_mips == 0u) {
        return false;
    }
    float2 span = max(hi - lo, float2(1.0, 1.0));
    uint mip = uint(clamp(ceil(log2(max(span.x, span.y))), 0.0, float(pc.hiz_mips - 1u)));
    uint offset = 0u;
    uint mw = pc.hiz_width;
    uint mh = pc.hiz_height;
    for (uint m = 0u; m < mip; ++m) {
        offset += mw * mh;
        mw = max(mw >> 1u, 1u);
        mh = max(mh >> 1u, 1u);
    }
    float *hiz = (float *)pc.hiz_addr + offset;
    float scale = exp2(-float(mip));
    int2 p0 = clamp(int2(floor(lo * scale)), int2(0, 0), int2(int(mw) - 1, int(mh) - 1));
    int2 p1 = clamp(int2(floor(hi * scale)), int2(0, 0), int2(int(mw) - 1, int(mh) - 1));
    float d00 = hiz[uint(p0.y) * mw + uint(p0.x)];
    float d10 = hiz[uint(p0.y) * mw + uint(p1.x)];
    float d01 = hiz[uint(p1.y) * mw + uint(p0.x)];
    float d11 = hiz[uint(p1.y) * mw + uint(p1.x)];
    bool rev_z = (pc.hiz_flags & 1u) != 0u;
    if (rev_z) {
        float tri_near = max(z0, max(z1, z2));
        float hiz_far = min(min(d00, d10), min(d01, d11));
        return tri_near + 1e-4 < hiz_far;
    } else {
        float tri_near = min(z0, min(z1, z2));
        float hiz_far = max(max(d00, d10), max(d01, d11));
        return tri_near - 1e-4 > hiz_far;
    }
}

bool drawn(Corner v0, Corner v1, Corner v2) {
    uint some = v0.sides | v1.sides | v2.sides;
    if ((some & ODD) != 0u) {
        return true;
    }
    uint clipped = (pc.flags & 4u) != 0u ? BEHIND_XY : BEHIND_XY | BEHIND_Z;
    if ((v0.sides & v1.sides & v2.sides & clipped) != 0u) {
        return false;
    }
    if ((some & NEAR) != 0u) {
        return true;
    }
    float2 p0 = v0.at;
    float2 p1 = v1.at;
    float2 p2 = v2.at;
    float2 lo = min(p0, min(p1, p2));
    float2 hi = max(p0, max(p1, p2));
    if (any(lo < -8192.0) || any(hi > 8192.0)) {
        return true;
    }
    float2 d1 = p1 - p0;
    float2 d2 = p2 - p0;
    float turn = d1.x * d2.y - d2.x * d1.y;
    float unsure = 4.0 * SLACK * (hi.x - lo.x + hi.y - lo.y) + 1e-3;
    if (((pc.flags & 1u) != 0u && turn > unsure) || ((pc.flags & 2u) != 0u && turn < -unsure)) {
        return false;
    }
    int2 a = int2(ceil(lo - SLACK - 0.5));
    int2 b = int2(floor(hi + SLACK - 0.5));
    if (any(a > b)) {
        return false;
    }
    if (hiz_occluded(lo, hi, v0.z, v1.z, v2.z)) {
        return false;
    }
    if (any(b - a >= SMALL)) {
        return true;
    }
    return (turn > -unsure && covers(p0, p1, p2, a, b, 1.0)) || (turn < unsure && covers(p0, p1, p2, a, b, -1.0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t vertices = pc.vertices_addr;
    uint64_t indices = pc.indices_addr;
    if (pc.words_addr != 0ul) {
        uint *words = (uint *)pc.words_addr;
        vertices = uint64_t(words[0]) | uint64_t(words[1]) << 32;
        indices = uint64_t(words[2]) | uint64_t(words[3]) << 32;
    }
    uint first = group.x * pc.vertices;
    if (lane < MOST / 32u) {
        stays[lane] = 0u;
    }
    for (uint v = lane; v < pc.vertices; v += 64u) {
        corners[v] = corner(((float4 *)(vertices + uint64_t(first + v) * uint64_t(pc.stride)))[0]);
    }
    GroupMemoryBarrierWithGroupSync();
    uint *list = (uint *)(indices + 12ul * uint64_t(group.x * pc.triangles));
    uint looked = 0u;
    for (uint t = lane; t < pc.triangles; t += 64u) {
        uint3 n = uint3(list[3u * t], list[3u * t + 1u], list[3u * t + 2u]);
        // Never written, or already nothing.
        if (n.x == n.y || n.y == n.z || n.x == n.z) {
            continue;
        }
        looked += 1u;
        uint3 k = min(n - first, uint3(pc.vertices - 1u));
        if (drawn(corners[k.x], corners[k.y], corners[k.z])) {
            packed[t] = k.x | k.y << 8 | k.z << 16;
            InterlockedOr(stays[t >> 5], 1u << (t & 31u));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint left = 0u;
    for (uint w = 0u; w < MOST / 32u; ++w) {
        left += countbits(stays[w]);
    }
    for (uint t = lane; t < pc.triangles; t += 64u) {
        uint word = t >> 5;
        uint bit = 1u << (t & 31u);
        if ((stays[word] & bit) == 0u) {
            continue;
        }
        uint place = countbits(stays[word] & (bit - 1u));
        for (uint w = 0u; w < word; ++w) {
            place += countbits(stays[w]);
        }
        list[place] = packed[t];
    }
    if (lane == 0u) {
        uint groups = pc.groups_addr != 0ul ? ((uint *)pc.groups_addr)[0] : pc.groups;
        ((uint *)indices)[6u * groups * pc.triangles + group.x] = left;
    }
    if (pc.counts_addr != 0ul) {
        uint all_looked = WaveActiveSum(looked);
        if (WaveIsFirstLane()) {
            uint *counts = (uint *)pc.counts_addr;
            InterlockedAdd(counts[0], all_looked);
        }
        if (lane == 0u) {
            uint *counts = (uint *)pc.counts_addr;
            InterlockedAdd(counts[1], left);
        }
    }
}
