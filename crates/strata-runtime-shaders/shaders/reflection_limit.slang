// Holds the title's resolved reflections to the light around (BDA only).
//
// Without rays every reflection misses and takes the environment cube: the
// open sky on every windscreen, pane and eye, indoors too. After the resolve
// each texel is held to a multiple of what the stand-in has around it
// (`ambient_fallback.slang`'s cells and points), hue kept, never raised.
//
// mode 0 = SKY : one group; the mean light of the cells that are sky.
// mode 1 = LIMIT : one thread a texel of the reflection.

static const uint CX = 64u;
static const uint CY = 36u;
static const uint CELLS = CX * CY;
static const uint PX = 160u;
static const uint PY = 90u;
// As `ambient_fallback.slang` lays its cells out.
static const uint RETURNED = 27u * CELLS + 1u;
static const uint OPEN_SKY = 28u * CELLS + 2u;
static const float TITLE_SHARE = 0.75;
// The share of the picture that is sky from which the camera is taken to be
// outdoors.
static const float OUTDOORS = 0.15;
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

struct ReflectionLimitPush {
    uint64_t src_addr;    // 0  : R9G9B9E5 in uint, or RGBA16F
    uint64_t cells_addr;  // 8
    uint64_t points_addr; // 16
    uint64_t sky_addr;    // 24 : one float4, written by SKY
    uint32_t width;       // 32
    uint32_t height;      // 36
    uint32_t mode;        // 40
    uint32_t rgba16f;     // 44
    float multiple;       // 48
    float carry;          // 52 : the kept light, to this pass's pre-exposure
};

[[vk::push_constant]]
ConstantBuffer<ReflectionLimitPush> pc;

groupshared float4 sums[64];

bool bad3(float3 v) {
    return any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

float3 unpack_rgb9e5(uint v) {
    float scale = exp2(float(v >> 27) - 24.0);
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}

// Rounds down: a limited texel must not come out above what it was.
uint pack_rgb9e5(float3 c) {
    c = clamp(c, float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
    float top = max(c.x, max(c.y, c.z));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 512.0 && e < 31) {
        e += 1;
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(c * scale), uint3(511u, 511u, 511u));
    return m.x | (m.y << 9) | (m.z << 18) | (uint(e) << 27);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    float4 *cells = (float4 *)pc.cells_addr;
    float4 *points = (float4 *)pc.points_addr;
    float4 *sky = (float4 *)pc.sky_addr;

    if (pc.mode == 0u) {
        float4 sum = float4(0.0, 0.0, 0.0, 0.0);
        for (uint i = gi; i < CELLS; i += 64u) {
            float3 c = cells[i].xyz;
            // Places as PLACE left them: the sky is past everything.
            if (cells[CELLS + 1u + i].z > 900.0 && !bad3(c)) {
                sum += float4(max(c, float3(0.0, 0.0, 0.0)), 1.0);
            }
        }
        sums[gi] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (gi < stride) {
                sums[gi] += sums[gi + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (gi == 0u) {
            sky[0] = float4(sums[0].xyz / max(sums[0].w, 1.0), sums[0].w);
        }
        return;
    }

    if (at.x >= pc.width || at.y >= pc.height) {
        return;
    }
    uint idx = at.y * pc.width + at.x;
    float3 c;
    float alpha = 1.0;
    if (pc.rgba16f != 0u) {
        uint2 v = ((uint2 *)pc.src_addr)[idx];
        c = float3(f16tof32(v.x & 0xffffu), f16tof32(v.x >> 16), f16tof32(v.y & 0xffffu));
        alpha = f16tof32(v.y >> 16);
        if (bad3(c)) {
            // Alpha's bits stay as they are.
            ((uint2 *)pc.src_addr)[idx] = uint2(0u, v.y & 0xffff0000u);
            return;
        }
    } else {
        c = unpack_rgb9e5(((uint *)pc.src_addr)[idx]);
    }

    // The light around: the points' mean at the four about the texel, or the
    // room's if that is more, with what surfaces send back between them.
    float2 g = (float2(at.xy) + 0.5) / float2(pc.width, pc.height) * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float3 local = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 4; ++k) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
        float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
        uint at0 = (uint(q.y) * PX + uint(q.x)) * 3u;
        local += b.x * b.y * float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);
    }
    float3 sent = cells[RETURNED].xyz / TITLE_SHARE;
    float3 bounces = bad3(sent) ? float3(1.0, 1.0, 1.0) : 1.0 / (1.0 - clamp(sent, 0.0, 0.7));
    float3 room = max(cells[CELLS].xyz, float3(0.0, 0.0, 0.0));
    float around = max(dot(local * bounces, LUMA), dot(room * bounces, LUMA));
    float top = pc.multiple * around;
    // Outdoors a surface does reflect the sky, which is brighter than the
    // mean of what is seen: up to the sky's own light then.
    float open = saturate(cells[OPEN_SKY].x / OUTDOORS);
    top = lerp(top, max(top, dot(sky[0].xyz, LUMA)), open) * pc.carry;
    // No estimate, no limit.
    if (!(top > 0.0)) {
        return;
    }
    float has = dot(c, LUMA);
    if (!(has > top)) {
        return;
    }
    c *= top / has;
    if (pc.rgba16f != 0u) {
        uint2 v = ((uint2 *)pc.src_addr)[idx];
        uint rg = f32tof16(c.x) | (f32tof16(c.y) << 16);
        ((uint2 *)pc.src_addr)[idx] = uint2(rg, f32tof16(c.z) | (v.y & 0xffff0000u));
    } else {
        ((uint *)pc.src_addr)[idx] = pack_rgb9e5(c);
    }
}
