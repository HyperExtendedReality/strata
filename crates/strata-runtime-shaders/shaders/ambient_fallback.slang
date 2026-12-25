// No-API Non-RT Ambient GI & Volumetric Air Fallback (Slang -> SPIR-V 1.6, BDA-only).
//
// Replaces missing ray-traced diffuse screen-probe irradiance when hardware RT / ScreenProbes
// tracing is skipped on non-RT GPUs (e.g. Radeon RX 580). Cell/SH-probe algorithm: mode 0 = KEEP :
// Average screen-space radiance (RGBA32F) into 64x36 cells. mode 1 = MEAN : Reduce 64x36 cells into
// cells[CELLS] slow EMA mean (1 group). mode 2 = PLACE : Project 64x36 cell centers from R32F depth
// with sky area cap. mode 3 = GATHER : LDS-tiled (64-thread Wave64) gather into 160x90 1st-order SH
// points. mode 4 = RAISE : Raise/bound R9G9B9E5 (packed uint32) diffuse probes with crease AO. mode
// 5 = AIR : Bound RGBA32F volumetric air probes against room + view radiance. mode 6 = REFLECT: The
// light around along the reflected direction, where the title's reflection rays took the sky's
// (`CS_RayMiss`). mode 7 = LEARN : Note the lit surfaces the picture before showed in a store by
// their place in the world. mode 8 = SELECT : List those of the store the picture does not show
// now, for GATHER to read after the cells.
//
// The store holds surfaces by place and facing, their light without the pre-exposure, filled from
// the picture instead of by rays: a sunlit wall goes on lighting the room when the camera turns
// from it.

static const uint CX = 64u;
static const uint CY = 36u;
static const uint CELLS = CX * CY;
static const uint PX = 160u;
static const uint PY = 90u;
static const uint GATHER_TILE = 64u;
// The diffuse light RAISE left at the 25 places of each cell the next KEEP
// reads.
static const uint ADDED = 2u * CELLS + 1u;
// The share of the light on it a surface is taken to send back where its colour
// is not at hand.
static const float SENT_BACK = 0.35;
// What the title takes the diffuse light times, besides the surface's colour:
// its occlusion. In the captures of run G295 (a room by day, a street at night)
// lit / (colour * light) peaks at 0.75 in every channel.
static const float TITLE_SHARE = 0.75;
// One float4: the share the surfaces seen send back of the light on them.
static const uint RETURNED = 27u * CELLS + 1u;
// The way each cell's surface faces, in view space (PLACE).
static const uint FACING = RETURNED + 1u;
// The store: one uint4 (how many SELECT listed), three float4 a surface held
// (place + key, facing + when last seen, light + 0), three a listed one.
static const uint HELD = 16384u;
static const uint LISTED = 4096u;
static const uint HELD_AT = 1u;
static const uint LISTED_AT = HELD_AT + 3u * HELD;
// Metres a surface held is wide, how far off one is taken in, and how long one
// not seen is kept.
static const float HELD_WIDE = 0.5;
static const float HELD_FAR = 40.0;
static const float HELD_FOR = 120.0;
// The most the strongest channel of the stand-in's light is over the weakest.
static const float MOST_CHROMA = 4.0;
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

static const uint FLAG_CONSTANT = 1u;
static const uint FLAG_SAFE_MODE = 2u;
static const uint FLAG_LARPFALL_SKY_CAP = 4u;
// bits 3..4 of pc.flags encode src_addr texel format for KEEP (mode 0) and AIR (mode 5):
//   0 = R32G32B32A32_SFLOAT (16 B/texel)
//   1 = R16G16B16A16_SFLOAT (8 B/texel)
//   2 = B10G11R11_UFLOAT_PACK32 (4 B/texel)
static const uint SRC_FMT_SHIFT = 3u;
static const uint SRC_FMT_MASK = 3u;
// RAISE: another image than the one the next KEEP finds again in the picture:
// what it adds is not noted.
static const uint FLAG_NOT_NOTED = 32u;

struct AmbientFallbackPush {
    uint64_t src_addr;       // 0  : RGBA32F radiance (0), R9G9B9E5 uint diffuse (4), RGBA32F air (5)
    uint64_t depth_addr;     // 8  : R32F scene depth (2, 3, 4)
    uint64_t cells_addr;     // 16 : (27 * CELLS + 1) * float4
    uint64_t points_addr;    // 24 : (PX * PY * 3) * float4
    uint32_t width;          // 32
    uint32_t height;         // 36
    uint32_t depth_slices;   // 40 : 1 for 2D, slices for 3D air volume
    uint32_t mode;           // 44 : 0=keep, 1=mean, 2=place, 3=gather, 4=raise, 5=air
    float level;             // 48 : estimate share (or constant level when FLAG_CONSTANT set)
    float floor_level;       // 52 : minimum ambient floor
    float most_mult;         // 56 : upper bound multiple for leftover probe data
    uint32_t flags;          // 60 : FLAG_*
    float follow;            // 64 : EMA alpha (0..1)
    float jump_factor;       // 68 : upward luminance jump snap factor (0 = disabled)
    float crease_strength;   // 72 : depth-crease AO strength (0..1)
    float crease_radius;     // 76 : depth-crease AO radius (metres)
    float near_plane;        // 80 : near plane distance
    float tan_y;             // 84 : tan(fov_y / 2)
    float air_multiple;      // 88 : volumetric air max multiple of room/spot
    float dt;                // 92 : frame delta seconds
    float carry;             // 96 : what the kept light this mode reads is times, to be in this pass's pre-exposure
    float pre;               // 100: the pre-exposure the cells are in (LEARN, SELECT)
    uint64_t albedo_addr;    // 104: the surfaces' colour, sRGB8 (RAISE; 0 = not at hand)
    uint64_t store_addr;     // 112: the store (LEARN, SELECT, GATHER; 0 = none)
};

[[vk::push_constant]]
ConstantBuffer<AmbientFallbackPush> pc;

groupshared float4 sh_pos[GATHER_TILE];
groupshared float3 sh_lit[GATHER_TILE];
groupshared float3 sh_face[GATHER_TILE];

// LEARN and SELECT read it at `src_addr`: the camera of the picture before and
// that of this one, in the world.
struct Camera {
    float4 at;    // xyz; w = tan of half the height seen
    float4 right; // w = tan of half the width seen
    float4 up;
    float4 ahead;
};
struct Cameras {
    Camera before;
    Camera now;
    float4 clock; // x = seconds
};

bool bad3(float3 v) {
    return any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

bool bad4(float4 v) {
    return any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

float3 unpack_rgb9e5(uint v) {
    float scale = exp2(float(v >> 27) - 24.0);
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}

uint pack_rgb9e5(float3 c) {
    float3 safe_c = float3(
        (isnan(c.x) || isinf(c.x)) ? 0.0 : c.x,
        (isnan(c.y) || isinf(c.y)) ? 0.0 : c.y,
        (isnan(c.z) || isinf(c.z)) ? 0.0 : c.z
    );
    safe_c = clamp(safe_c, float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
    float top = max(safe_c.x, max(safe_c.y, safe_c.z));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5 && e < 31) {
        e += 1;
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(safe_c * scale + 0.5), uint3(511u, 511u, 511u));
    return m.x | (m.y << 9) | (m.z << 18) | (uint(e) << 27);
}

float decode_ufloat(uint bits, uint mant_bits) {
    uint mant_mask = (1u << mant_bits) - 1u;
    uint e = (bits >> mant_bits) & 31u;
    uint m = bits & mant_mask;
    if (e == 0u) {
        return float(m) * exp2(-14.0 - float(mant_bits));
    }
    if (e == 31u) {
        return (m != 0u) ? 0.0 : 65024.0;
    }
    return (1.0 + float(m) / float(1u << mant_bits)) * exp2(float(e) - 15.0);
}

uint encode_ufloat(float v, uint mant_bits) {
    if (isnan(v) || isinf(v) || v <= 0.0) {
        return (isinf(v) && v > 0.0) ? ((30u << mant_bits) | ((1u << mant_bits) - 1u)) : 0u;
    }
    float max_v = (mant_bits == 6u) ? 65024.0 : 64512.0;
    uint h = f32tof16(min(v, max_v));
    // f16 has 10 mantissa bits; keep top `mant_bits` and 5-bit exponent (sign=0).
    uint drop = 10u - mant_bits;
    return (h >> drop) & ((1u << (5u + mant_bits)) - 1u);
}

float4 load_hdr(uint64_t addr, uint idx, uint fmt) {
    if (fmt == 1u) {
        uint2 v = ((uint2 *)addr)[idx];
        return float4(
            f16tof32(v.x & 0xffffu),
            f16tof32(v.x >> 16),
            f16tof32(v.y & 0xffffu),
            f16tof32(v.y >> 16)
        );
    }
    if (fmt == 2u) {
        uint p = ((uint *)addr)[idx];
        return float4(
            decode_ufloat(p & 0x7ffu, 6u),
            decode_ufloat((p >> 11) & 0x7ffu, 6u),
            decode_ufloat((p >> 22) & 0x3ffu, 5u),
            1.0
        );
    }
    return ((float4 *)addr)[idx];
}

void store_hdr(uint64_t addr, uint idx, uint fmt, float3 rgb, float alpha) {
    if (fmt == 1u) {
        uint rg = (f32tof16(rgb.x) & 0xffffu) | (f32tof16(rgb.y) << 16);
        uint ba = (f32tof16(rgb.z) & 0xffffu) | (f32tof16(alpha) << 16);
        ((uint2 *)addr)[idx] = uint2(rg, ba);
        return;
    }
    if (fmt == 2u) {
        uint r = encode_ufloat(rgb.x, 6u);
        uint g = encode_ufloat(rgb.y, 6u);
        uint b = encode_ufloat(rgb.z, 5u);
        ((uint *)addr)[idx] = r | (g << 11) | (b << 22);
        return;
    }
    ((float4 *)addr)[idx] = float4(rgb, alpha);
}

float3 seen_point(int2 p, float2 size) {
    if (pc.depth_addr == 0ul || pc.width == 0u || pc.height == 0u) {
        return float3(0.0, 0.0, 10.0);
    }
    int2 clamped = clamp(p, int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
    float d = ((float *)pc.depth_addr)[uint(clamped.y) * pc.width + uint(clamped.x)];
    if (isnan(d) || isinf(d)) {
        d = 0.0;
    }
    float near_p = max(pc.near_plane, 1e-4);
    float z = min(near_p / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(clamped) + 0.5) / size * 2.0 - 1.0;
    float ty = max(pc.tan_y, 1e-4);
    return float3(ndc.x * ty * (size.x / max(size.y, 1.0)) * z, -ndc.y * ty * z, z);
}

// The way the surface at `p` (seen at `c`) faces, towards the eye.
float3 facing_at(int2 p, float3 c, float2 size) {
    float3 l = seen_point(p + int2(-1, 0), size);
    float3 r = seen_point(p + int2(1, 0), size);
    float3 u = seen_point(p + int2(0, -1), size);
    float3 d = seen_point(p + int2(0, 1), size);
    float3 dx = (abs(l.z - c.z) < abs(r.z - c.z)) ? (c - l) : (r - c);
    float3 dy = (abs(u.z - c.z) < abs(d.z - c.z)) ? (c - u) : (d - c);
    float3 n = normalize(cross(dy, dx) + float3(0.0, 0.0, -1e-9));
    return dot(n, c) > 0.0 ? -n : n;
}

float3 srgb8(uint v) {
    float3 c = float3(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u)) / 255.0;
    return lerp(pow((c + 0.055) / 1.055, 2.4), c / 12.92, float3(c <= 0.04045));
}

// A share in [0, 1] for each channel in the 24 bits a float holds exactly.
float pack_share(float3 c) {
    uint3 v = uint3(saturate(c) * 255.0 + 0.5);
    return float(v.x | (v.y << 8) | (v.z << 16));
}

float3 unpack_share(float f) {
    uint v = uint(clamp(f, 0.0, 16777215.0));
    return float3(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u)) / 255.0;
}

// What light between surfaces that send back `cells[RETURNED]` of it adds up
// to: 1 + s + s^2 + ...
float3 bounces(float4 *cells) {
    float3 s = cells[RETURNED].xyz;
    return bad3(s) ? float3(1.0, 1.0, 1.0) : 1.0 / (1.0 - clamp(s, 0.0, 0.6));
}

uint held_key(int3 at, float3 n) {
    float3 a = abs(n);
    uint side = a.x > a.y ? (a.x > a.z ? 0u : 2u) : (a.y > a.z ? 1u : 2u);
    side = side * 2u + ((side == 0u ? n.x : (side == 1u ? n.y : n.z)) < 0.0 ? 1u : 0u);
    uint h = uint(at.x) * 0x8da6b343u ^ uint(at.y) * 0xd8163841u ^ uint(at.z) * 0xcb1ab31fu ^ side * 0x9e3779b9u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    if (pc.cells_addr == 0ul || pc.points_addr == 0ul) {
        return;
    }
    float4 *cells = (float4 *)pc.cells_addr;
    float4 *points = (float4 *)pc.points_addr;
    bool safe_mode = (pc.flags & FLAG_SAFE_MODE) != 0u;
    float4 *store = (float4 *)pc.store_addr;
    bool sky_cap = (pc.flags & FLAG_LARPFALL_SKY_CAP) != 0u;
    uint src_fmt = (pc.flags >> SRC_FMT_SHIFT) & SRC_FMT_MASK;

    if (pc.mode == 0u) {
        // KEEP: average 5x5 subsamples per cell from screen radiance.
        if (at.x >= CX || at.y >= CY || pc.src_addr == 0ul || pc.width == 0u || pc.height == 0u) {
            return;
        }
        float3 sum = float3(0.0, 0.0, 0.0);
        float3 sent = float3(0.0, 0.0, 0.0);
        for (uint y = 0u; y < 5u; ++y) {
            for (uint x = 0u; x < 5u; ++x) {
                float2 uv = (float2(at.xy) + (float2(x, y) + 0.5) / 5.0) / float2(CX, CY);
                uint2 p = min(uint2(uv * float2(pc.width, pc.height)), uint2(pc.width - 1u, pc.height - 1u));
                float3 c = load_hdr(pc.src_addr, p.y * pc.width + p.x, src_fmt).xyz;
                if (bad3(c)) {
                    c = float3(0.0, 0.0, 0.0);
                }
                // Not the stand-in's own light, reflected: fed back to itself
                // it climbed until a street at three at night was lit as by
                // day (run G284). All of the light left there is taken off,
                // not only what that frame added: the resolve's history hands
                // the stand-in's light back as the title's own, and a room
                // went deep red (run G294, red against blue 70 to 1).
                // Noted as what the surface sent of it.
                float4 noted = cells[ADDED + (at.y * CX + at.x) * 25u + y * 5u + x];
                float3 added = noted.xyz;
                sent += unpack_share(noted.w);
                if (bad3(added)) {
                    added = float3(0.0, 0.0, 0.0);
                }
                added = max(added, float3(0.0, 0.0, 0.0)) * pc.carry;
                c = max(c - added, float3(0.0, 0.0, 0.0));
                sum += c / max(1.0, dot(c, LUMA) / 20.0);
            }
        }
        cells[at.y * CX + at.x] = float4(sum / 25.0, pack_share(sent / 25.0));
    } else if (pc.mode == 1u) {
        // MEAN: parallel 64-thread tree reduction of 64x36 cells into slow EMA mean at cells[CELLS].
        // Dispatched with groups [1, 1, 1]; all 64 threads participate in the barriers.
        float3 partial = float3(0.0, 0.0, 0.0);
        float weight = 0.0;
        float3 sent = float3(0.0, 0.0, 0.0);
        for (uint i = gi; i < CELLS; i += GATHER_TILE) {
            float3 c = cells[i].xyz;
            // The sky hardly counts for the light around: places as PLACE
            // left them the frame before.
            float w = cells[CELLS + 1u + i].z > 900.0 ? 0.05 : 1.0;
            weight += w;
            sent += unpack_share(cells[i].w);
            if (!bad3(c)) {
                partial += w * max(c, float3(0.0, 0.0, 0.0));
            }
        }
        sh_lit[gi] = partial;
        sh_face[gi] = sent;
        sh_pos[gi] = float4(weight, 0.0, 0.0, 0.0);
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = GATHER_TILE >> 1u; stride > 0u; stride >>= 1u) {
            if (gi < stride) {
                sh_lit[gi] += sh_lit[gi + stride];
                sh_face[gi] += sh_face[gi + stride];
                sh_pos[gi].x += sh_pos[gi + stride].x;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (gi != 0u) {
            return;
        }
        float3 sum = sh_lit[0];
        float4 was = cells[CELLS];
        if (safe_mode && bad4(was)) {
            was = float4(0.0, 0.0, 0.0, 0.0);
        }
        was.xyz *= pc.carry;
        float3 now = sum / max(sh_pos[0].x, 1.0);
        if (safe_mode && bad3(now)) {
            now = float3(0.0, 0.0, 0.0);
        }
        float a = max(dot(now, LUMA), 1e-5);
        float b = max(dot(was.xyz, LUMA), 1e-5);
        // Either way: only upwards, the light of a sky by day stayed over the
        // street at three at night shown after it (run G293: a hundred times
        // brighter, and a twentieth less a frame).
        bool jumped = pc.jump_factor > 0.0 && max(a / b, b / a) > pc.jump_factor;
        float follow = clamp(pc.follow, 0.0, 1.0);
        float age = (was.w > 0.0 && !jumped) ? (was.w + max(pc.dt, 0.0)) : 0.001;
        float3 updated = (was.w > 0.0) ? lerp(was.xyz, now, jumped ? 1.0 : follow) : now;
        cells[CELLS] = float4(updated, age);
        // The sky sends nothing back: it counts as 0.
        float3 share = sh_face[0] / float(CELLS);
        float4 held = cells[RETURNED];
        cells[RETURNED] = float4(held.w > 0.0 && !bad4(held) && !jumped ? lerp(held.xyz, share, follow) : share, 1.0);
    } else if (pc.mode == 2u) {
        // PLACE: view-space cell center + area weight (sky cap prevents window blowout).
        if (at.x >= CX || at.y >= CY || pc.width == 0u || pc.height == 0u) {
            return;
        }
        float2 size = float2(pc.width, pc.height);
        int2 px = int2((float2(at.xy) + 0.5) * size / float2(CX, CY));
        float3 p = seen_point(px, size);
        float area_w = sky_cap ? ((p.z >= 200.0) ? 0.02 : min(p.z * p.z, 25.0)) : (p.z * p.z);
        cells[CELLS + 1u + at.y * CX + at.x] = float4(p, area_w);
        cells[FACING + at.y * CX + at.x] = float4(facing_at(px, p, size), 0.0);
    } else if (pc.mode == 3u) {
        // GATHER: LDS-tiled 64-thread reduction into 160x90 1st-order SH probes.
        float2 size = float2(max(pc.width, 1u), max(pc.height, 1u));
        bool valid = (at.x < PX && at.y < PY);
        uint2 safe_at = min(at.xy, uint2(PX - 1u, PY - 1u));
        float3 p = seen_point(int2((float2(safe_at) + 0.5) * size / float2(PX, PY)), size);
        float r2 = 0.25 + 0.0025 * p.z * p.z;
        float r2_q = 0.25 * r2;
        float whole = 0.0;
        float3 toward = float3(0.0, 0.0, 0.0);
        float3 light = float3(0.0, 0.0, 0.0);
        float3 red = float3(0.0, 0.0, 0.0);
        float3 green = float3(0.0, 0.0, 0.0);
        float3 blue = float3(0.0, 0.0, 0.0);
        for (uint base = 0u; base < CELLS; base += GATHER_TILE) {
            sh_pos[gi] = cells[CELLS + 1u + base + gi];
            sh_lit[gi] = cells[base + gi].xyz;
            GroupMemoryBarrierWithGroupSync();
            for (uint k = 0u; k < GATHER_TILE; ++k) {
                float4 c = sh_pos[k];
                float3 L = sh_lit[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w * rcp(dd + r2);
                float3 wdir = d * (w * rsqrt(dd + r2_q));
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.x * wdir;
                green += L.y * wdir;
                blue += L.z * wdir;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        // The lit surfaces the picture does not show.
        uint listed = pc.store_addr != 0ul ? min(((uint *)pc.store_addr)[0], LISTED) : 0u;
        for (uint base = 0u; base < listed; base += GATHER_TILE) {
            bool there = base + gi < listed;
            uint e = LISTED_AT + (base + gi) * 3u;
            sh_pos[gi] = there ? store[e] : float4(0.0, 0.0, 0.0, 0.0);
            sh_face[gi] = there ? store[e + 1u].xyz : float3(0.0, 0.0, 0.0);
            sh_lit[gi] = there ? store[e + 2u].xyz : float3(0.0, 0.0, 0.0);
            GroupMemoryBarrierWithGroupSync();
            for (uint k = 0u; k < GATHER_TILE; ++k) {
                float4 c = sh_pos[k];
                float3 L = sh_lit[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float away = rsqrt(dd + r2_q);
                // Only what faces this way: a wall's outside does not light the
                // room behind it. Twice, for an even spread to come to one.
                float w = c.w * 2.0 * saturate(-dot(sh_face[k], d) * away) * rcp(dd + r2);
                float3 wdir = d * (w * away);
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.x * wdir;
                green += L.y * wdir;
                blue += L.z * wdir;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (!valid) {
            return;
        }
        float inv_w = rcp(max(whole, 1e-6));
        light *= inv_w;
        toward *= inv_w;
        uint at0 = (at.y * PX + at.x) * 3u;
        points[at0] = float4(red * inv_w - light.x * toward, light.x);
        points[at0 + 1u] = float4(green * inv_w - light.y * toward, light.y);
        points[at0 + 2u] = float4(blue * inv_w - light.z * toward, light.z);
    } else if (pc.mode == 4u) {
        // RAISE: raise/bound diffuse R9G9B9E5 (packed uint32) screen-probe UAV.
        if (at.x >= pc.width || at.y >= pc.height || pc.src_addr == 0ul) {
            return;
        }
        // The title's light is packed RGB9E5 in 32_UINT, or, stored through a
        // 5_9_9_9 view the host cannot store to, held as RGBA16F.
        bool light_f16 = src_fmt == 1u;
        uint *light_buf = (uint *)pc.src_addr;
        uint idx = at.y * pc.width + at.x;
        float2 size = float2(pc.width, pc.height);
        int2 p = int2(at.xy);
        float3 c = seen_point(p, size);
        float3 n = facing_at(p, c, size);
        float open = 1.0;
        float radius = max(pc.crease_radius, 0.01);
        float px_r = min(radius * size.y / max(2.0 * max(pc.tan_y, 1e-4) * c.z, 1e-4), 128.0);
        float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
        if (pc.crease_strength > 0.0 && px_r >= 1.5 && c.z < 400.0 && pc.depth_addr != 0ul) {
            float sum = 0.0;
            const int N = 12;
            for (int i = 0; i < N; ++i) {
                float a = float(i) * 2.399963 + noise * 6.2831853;
                float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5) / float(N)) * px_r);
                float3 v = seen_point(p + int2(round(o)), size) - c;
                float vv = dot(v, v);
                float over = dot(v, n) - 0.004 * c.z - 0.005;
                float range_w = saturate(1.0 - vv / (radius * radius));
                if (sky_cap) {
                    range_w *= saturate(1.0 - abs(v.z) / max(0.12 * c.z, 0.20));
                }
                sum += max(over, 0.0) / sqrt(vv + 1e-6) * range_w;
            }
            open = saturate(1.0 - pc.crease_strength * 2.0 * sum / float(N));
        }
        if ((pc.flags & FLAG_CONSTANT) != 0u) {
            float3 found = float3(1.0, 0.98, 0.94) * max(pc.level, 0.0) * open;
            if (light_f16) {
                store_hdr(pc.src_addr, idx, src_fmt, found, 1.0);
            } else {
                light_buf[idx] = pack_rgb9e5(found);
            }
            return;
        }
        float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        float4 sr = float4(0.0, 0.0, 0.0, 0.0);
        float4 sg = float4(0.0, 0.0, 0.0, 0.0);
        float4 sb = float4(0.0, 0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (int k = 0; k < 4; ++k) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
            float z = seen_point(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
            float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
            float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / max(c.z, 1e-4));
            uint at0 = (uint(q.y) * PX + uint(q.x)) * 3u;
            sr += w * points[at0];
            sg += w * points[at0 + 1u];
            sb += w * points[at0 + 2u];
            wsum += w;
        }
        wsum = max(wsum, 1e-6);
        float3 all = float3(sr.w, sg.w, sb.w) / wsum;
        float3 found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / wsum;
        found = clamp(found, 0.2 * all, 2.5 * all);
        float3 room_mean = max(cells[CELLS].xyz, float3(0.0, 0.0, 0.0));
        found = lerp(found, room_mean, 0.2) * bounces(cells) * pc.carry * max(pc.level, 0.0) * open;
        room_mean *= pc.carry;
        // No albedo to take out of what surfaces send, so their colour comes
        // back with the light: keep it within MOST_CHROMA, same luminance.
        float hi = max(found.x, max(found.y, found.z));
        float lo = min(found.x, min(found.y, found.z));
        if (hi > MOST_CHROMA * lo) {
            float y = dot(found, LUMA);
            float t = (hi - MOST_CHROMA * lo) / max((MOST_CHROMA - 1.0) * y + hi - MOST_CHROMA * lo, 1e-12);
            found = lerp(found, float3(y, y, y), saturate(t));
        }
        float least = max(pc.floor_level, 0.0);
        if (least > 0.0) {
            float ml = dot(room_mean, LUMA);
            float3 tint = (ml > 1e-5) ? clamp(room_mean / ml, 0.6, 1.6) : float3(1.0, 0.98, 0.94);
            found = max(found, tint * least * open);
        }
        if (safe_mode && bad3(found)) {
            found = float3(1.0, 0.98, 0.94) * least * open;
        }
        float3 was = light_f16
            ? load_hdr(pc.src_addr, idx, src_fmt).xyz
            : unpack_rgb9e5(light_buf[idx]);
        if (safe_mode && bad3(was)) {
            was = float3(0.0, 0.0, 0.0);
        }
        if (was.y < 0.5 * min(was.x, was.z) && max(was.x, was.z) > 0.02) {
            was = float3(0.0, 0.0, 0.0);
        }
        float bound = max(pc.most_mult, 1.0);
        float top = safe_mode
            ? max(max(dot(found, LUMA), least) * bound, 1e-6)
            : max(dot(found, LUMA) * bound, 1e-6);
        float has = dot(was, LUMA);
        was *= min(1.0, top / max(has, 1e-6));
        float3 written = max(was, found);
        if (safe_mode && bad3(written)) {
            written = found;
        }
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1u, CY - 1u));
        uint2 sub = min(uint2((gc - float2(cell)) * 5.0), uint2(4u, 4u));
        uint2 place = uint2((float2(cell) + (float2(sub) + 0.5) / 5.0) * size / float2(CX, CY));
        if (place.x == at.x && place.y == at.y && (pc.flags & FLAG_NOT_NOTED) == 0u) {
            // What the surface sends of it. The sky reflects nothing.
            float3 share = pc.albedo_addr != 0ul
                ? TITLE_SHARE * srgb8(((uint *)pc.albedo_addr)[idx])
                : float3(SENT_BACK, SENT_BACK, SENT_BACK);
            if (c.z > 900.0) {
                share = float3(0.0, 0.0, 0.0);
            }
            cells[ADDED + (cell.y * CX + cell.x) * 25u + sub.y * 5u + sub.x] =
                float4(share * written, pc.albedo_addr != 0ul ? pack_share(share) : 0.0);
        }
        if (light_f16) {
            store_hdr(pc.src_addr, idx, src_fmt, written, 1.0);
        } else {
            light_buf[idx] = pack_rgb9e5(written);
        }
    } else if (pc.mode == 6u) {
        // REFLECT: the image, half the picture's size, is `depth_slices` = width |
        // height << 16; `level` is the share of the estimate, `air_multiple` that
        // of the title's sky kept, no brighter than the estimate.
        uint2 whole = uint2(pc.depth_slices & 0xffffu, pc.depth_slices >> 16);
        if (any(at.xy >= whole) || pc.src_addr == 0ul) {
            return;
        }
        float2 size = float2(pc.width, pc.height);
        int2 p = int2((float2(at.xy) + 0.5) * size / float2(whole));
        float3 c = seen_point(p, size);
        // Nothing is reflected by the sky.
        if (c.z >= 999.0) {
            return;
        }
        float3 n = facing_at(p, c, size);
        float3 v = normalize(c);
        float3 ray = v - 2.0 * dot(v, n) * n;
        float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        float4 sr = float4(0.0, 0.0, 0.0, 0.0);
        float4 sg = float4(0.0, 0.0, 0.0, 0.0);
        float4 sb = float4(0.0, 0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (int k = 0; k < 4; ++k) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
            float z = seen_point(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
            float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
            float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / max(c.z, 1e-4));
            uint at0 = (uint(q.y) * PX + uint(q.x)) * 3u;
            sr += w * points[at0];
            sg += w * points[at0 + 1u];
            sb += w * points[at0 + 2u];
            wsum += w;
        }
        wsum = max(wsum, 1e-6);
        float3 all = float3(sr.w, sg.w, sb.w) / wsum;
        // Radiance from the first moments: three times the direction's share
        // for an even spread of directions, a little less for a smooth image.
        float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / wsum;
        found = clamp(found, 0.1 * all, 3.0 * all);
        found = lerp(found, max(cells[CELLS].xyz, float3(0.0, 0.0, 0.0)), 0.2) * bounces(cells) * pc.carry * max(pc.level, 0.0);
        found = bad3(found) ? float3(0.0, 0.0, 0.0) : max(found, float3(0.0, 0.0, 0.0));
        uint idx = at.y * whole.x + at.x;
        float4 held = load_hdr(pc.src_addr, idx, src_fmt);
        float3 was = bad3(held.xyz) ? float3(0.0, 0.0, 0.0) : max(held.xyz, float3(0.0, 0.0, 0.0));
        if (was.y < 0.5 * min(was.x, was.z) && max(was.x, was.z) > 0.02) {
            was = float3(0.0, 0.0, 0.0);
        }
        was *= min(1.0, dot(found, LUMA) / max(dot(was, LUMA), 1e-6));
        store_hdr(pc.src_addr, idx, src_fmt, lerp(found, was, saturate(pc.air_multiple)), held.w);
    } else if (pc.mode == 7u) {
        // LEARN: before PLACE, so the places are still those of the picture the
        // cells' light was kept from.
        if (at.x >= CX || at.y >= CY || pc.src_addr == 0ul || pc.store_addr == 0ul) {
            return;
        }
        Cameras *cams = (Cameras *)pc.src_addr;
        uint i = at.y * CX + at.x;
        float4 place = cells[CELLS + 1u + i];
        float3 faces = cells[FACING + i].xyz;
        float3 c = cells[i].xyz;
        if (place.w <= 0.0 || place.z <= 0.2 || place.z > HELD_FAR || bad3(c) || bad3(faces) || !(pc.pre > 0.0)) {
            return;
        }
        Camera cam = cams->before;
        float3 where = cam.at.xyz + cam.right.xyz * place.x + cam.up.xyz * place.y + cam.ahead.xyz * place.z;
        float3 n = cam.right.xyz * faces.x + cam.up.xyz * faces.y + cam.ahead.xyz * faces.z;
        uint key = held_key(int3(floor(where / HELD_WIDE)), n);
        uint e = HELD_AT + (key % HELD) * 3u;
        // Its place is taken as a number; 0 is none.
        float mark = float((key >> 8) | 1u);
        float now = cams->clock.x;
        float3 lit = max(c, float3(0.0, 0.0, 0.0)) / pc.pre;
        float4 had = store[e];
        if (had.w == mark) {
            float4 was = store[e + 2u];
            if (!bad3(was.xyz)) {
                lit = lerp(was.xyz, lit, 0.3);
            }
        } else if (had.w != 0.0 && now - store[e + 1u].w < 1.0) {
            // Another surface seen just now has the slot.
            return;
        }
        store[e] = float4(where, mark);
        store[e + 1u] = float4(n, now);
        store[e + 2u] = float4(lit, 0.0);
    } else if (pc.mode == 8u) {
        // SELECT: 64 surfaces a group; `depth_slices` is 0 for the pass before
        // it, which empties the list.
        if (pc.src_addr == 0ul || pc.store_addr == 0ul) {
            return;
        }
        if (pc.depth_slices == 0u) {
            if (gi == 0u && at.x == 0u) {
                ((uint *)pc.store_addr)[0] = 0u;
            }
            return;
        }
        uint i = (at.x / 8u) * 64u + gi;
        if (i >= HELD) {
            return;
        }
        uint e = HELD_AT + i * 3u;
        float4 there = store[e];
        if (there.w == 0.0) {
            return;
        }
        Cameras *cams = (Cameras *)pc.src_addr;
        float4 faces = store[e + 1u];
        float unseen = cams->clock.x - faces.w;
        if (!(unseen >= 0.0) || unseen > HELD_FOR || bad3(there.xyz)) {
            store[e].w = 0.0;
            return;
        }
        Camera cam = cams->now;
        float3 d = there.xyz - cam.at.xyz;
        float dd = dot(d, d);
        if (dd > HELD_FAR * HELD_FAR) {
            return;
        }
        float3 v = float3(dot(d, cam.right.xyz), dot(d, cam.up.xyz), dot(d, cam.ahead.xyz));
        if (v.z > 0.2 && abs(v.x) < v.z * cam.right.w && abs(v.y) < v.z * cam.at.w) {
            float2 size = float2(pc.width, pc.height);
            float2 uv = float2(v.x / (v.z * cam.right.w), -v.y / (v.z * cam.at.w)) * 0.5 + 0.5;
            float seen = seen_point(int2(uv * size), size).z;
            if (seen > v.z + 1.0 + 0.05 * v.z) {
                // Seen through: it is gone.
                store[e].w = 0.0;
                return;
            }
            if (seen > v.z - HELD_WIDE - 0.05 * v.z) {
                // On screen: the cells have it.
                return;
            }
        }
        uint slot;
        InterlockedAdd(((uint *)pc.store_addr)[0], 1u, slot);
        if (slot >= LISTED) {
            return;
        }
        // The cells' weights are places' areas over a cell's at one metre, those
        // beyond five metres less (PLACE).
        float cell = 4.0 * cam.right.w * cam.at.w / float(CELLS);
        float weight = HELD_WIDE * HELD_WIDE / max(cell, 1e-6) * min(1.0, 25.0 / max(dd, 1e-3))
            * (1.0 - unseen / HELD_FOR);
        uint o = LISTED_AT + slot * 3u;
        store[o] = float4(v, weight);
        store[o + 1u] = float4(dot(faces.xyz, cam.right.xyz), dot(faces.xyz, cam.up.xyz), dot(faces.xyz, cam.ahead.xyz), 0.0);
        store[o + 2u] = float4(store[e + 2u].xyz * pc.pre, 0.0);
    } else if (pc.mode == 5u) {
        // AIR: bound volumetric air-probe volume against room + spot radiance.
        if (at.x >= pc.width || at.y >= pc.height || at.z >= max(pc.depth_slices, 1u) || pc.src_addr == 0ul) {
            return;
        }
        uint idx = (at.z * pc.height + at.y) * pc.width + at.x;
        float4 v = load_hdr(pc.src_addr, idx, src_fmt);
        float3 c = v.xyz;
        if (safe_mode && bad3(c)) {
            store_hdr(pc.src_addr, idx, src_fmt, float3(0.0, 0.0, 0.0), v.w);
            return;
        }
        if (pc.air_multiple <= 0.0) {
            return;
        }
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(pc.width, pc.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));
        uint at0 = (q.y * PX + q.x) * 3u;
        float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);
        float far = float(at.z) / float(max(pc.depth_slices, 1u));
        float room = max(dot(cells[CELLS].xyz, LUMA) * pc.carry, 1e-4);
        float here = max(dot(seen_there, LUMA) * pc.carry, 1e-4);
        float ref_luma = sky_cap ? lerp(min(room, here), here, far * far) : lerp(room, here, far);
        float cap = pc.air_multiple * ref_luma;
        float has = dot(c, LUMA);
        if (has > cap && has > 1e-6) {
            store_hdr(pc.src_addr, idx, src_fmt, c * (cap / has), v.w);
        }
    }
}
