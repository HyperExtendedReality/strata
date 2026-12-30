// What the passes of the software light share (`ambient_fallback.slang`, `light_trace.slang`): the
// places of what they keep, their push constants, and how they read the depth.

static const uint CX = 64u;
static const uint CY = 36u;
static const uint CELLS = CX * CY;
static const uint PX = 160u;
static const uint PY = 90u;
static const uint GATHER_TILE = 64u;
// The trace's store (`light_trace.slang`) begins with the light at the places KEEP reads, one by one,
// and the depth they were seen at; after them its pyramid's first level, two float4 each.
static const uint PLACES = 25u * CELLS;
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
// One float4: the share the surfaces seen send back of the light on them, and 1
// + what lamps past SAMPLED_MOST add to the mean.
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
// not seen is kept: seconds the camera moved, not those it stood still, or a
// room goes dark while nothing in it changes (run G296, in two minutes).
static const float HELD_WIDE = 0.5;
static const float HELD_FAR = 40.0;
static const float HELD_FOR = 600.0;
// The most square metres (at one metre) a place seen counts as. Past it, it
// counts less than it fills of what is seen: the yard outside a window at 20 m
// was a sixteenth of its light with 25, and the room dark.
static const float MOST_AREA = 400.0;
// What a far place and the sky count at least of what they fill, seen from a
// room; and the share of the picture that is sky from which the camera is taken
// to be outdoors, where they light all there is and count in full. The sky
// hardly counted at all, and shade by day was black (run G297).
static const float FAR_LEAST = 0.25;
static const float OUTDOORS = 0.15;
// What a place in the picture counts at least, however it faces: a flat wall
// that is all there is to see still has a light around it.
static const float LEAST_FACING = 0.04;
// One float4: the share of the cells that are sky (MEAN).
static const uint OPEN_SKY = FACING + CELLS;
// One float4: the slow mean of the cells indoors by the title's own mark, and
// their share of the picture (0: too few to say). The mean of everything seen
// takes the yard outside the window for the room, or the night for its lamps.
static const uint INSIDE = OPEN_SKY + 1u;
static const uint LEAST_INSIDE = CELLS / 32u;
// The bit of the stencil the title marks surfaces indoors with.
static const uint INDOORS = 8u;
// What a surface indoors gets at least of the room's mean light: the corners
// nothing lit is near of are lit by what the picture does not show.
static const float ROOM_LEAST = 0.5;
// Past this a sample says little of its cell: a glint one frame hits and the
// next misses. What is brighter counts by every pixel instead, up to
// BRIGHTEST. Cut off here, a ceiling lamp some 200 bright lit its corridor with
// a tenth of its light (run G296).
static const float SAMPLED_MOST = 20.0;
static const float BRIGHTEST = 4096.0;
// The most the strongest channel of the stand-in's light is over the weakest.
static const float MOST_CHROMA = 4.0;
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

static const uint FLAG_CONSTANT = 1u;
static const uint FLAG_SAFE_MODE = 2u;
static const uint FLAG_SKY_CAP = 4u;
// bits 3..4 of pc.flags encode src_addr texel format for KEEP (mode 0) and AIR (mode 5):
//   0 = R32G32B32A32_SFLOAT (16 B/texel)
//   1 = R16G16B16A16_SFLOAT (8 B/texel)
//   2 = B10G11R11_UFLOAT_PACK32 (4 B/texel)
static const uint SRC_FMT_SHIFT = 3u;
static const uint SRC_FMT_MASK = 3u;
// RAISE: another image than the one the next KEEP finds again in the picture:
// what it adds is not noted.
static const uint FLAG_NOT_NOTED = 32u;
// GATHER, RAISE: what is seen from each point is looked for in the depth.
static const uint FLAG_NEAR = 64u;
// RAISE: the image is what rough surfaces reflect, not what falls on them.
static const uint FLAG_GLOSSY = 128u;
// RAISE: `store_addr` holds how open each pixel is (`cortao.slang`).
static const uint FLAG_OPEN = 256u;
// CASCADE: 4 raymarch steps per ray instead of 6 (Balanced/Low/UltraLow presets).
static const uint FLAG_FAST_STEPS = 512u;
// RAISE: 6-tap crease AO spiral instead of 12-tap (Balanced/Low/UltraLow presets).
static const uint FLAG_HALF_CREASE = 1024u;
// The GGX lobe such a surface sees by, of the roughness 0.6 in the middle of those the title sends
// that way (it does not say which image holds it): how far its strongest direction is from the facing
// to the mirror's (Lagarde and de Rousiers 2014), and how much narrower than a cosine's it is.
static const float LOBE_MIRRORED = 0.74;
static const float LOBE_NARROWER = 1.22;
// Planes around the line of sight a point looks along, steps to either side in
// each (each about twice as far as the one before), and the parts of a half
// circle a plane is divided in: a bit each.
static const uint NEAR_PLANES = 4u;
static const uint NEAR_STEPS = 8u;
static const uint NEAR_PARTS = 32u;
// What a surface seen from behind is taken to send, against the mean.
static const float SEEN_BEHIND = 0.5;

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
    uint64_t marks_addr;     // 120: the title's stencil, a byte a pixel (PLACE, RAISE; 0 = not at hand)
};

[[vk::push_constant]]
ConstantBuffer<AmbientFallbackPush> pc;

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

bool indoors_at(int2 p) {
    if (pc.marks_addr == 0ul) {
        return false;
    }
    int2 q = clamp(p, int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
    uint i = uint(q.y) * pc.width + uint(q.x);
    return (((((uint *)pc.marks_addr)[i >> 2] >> (8u * (i & 3u))) & INDOORS) != 0u);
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
    float3 s = cells[RETURNED].xyz / TITLE_SHARE;
    return bad3(s) ? float3(1.0, 1.0, 1.0) : 1.0 / (1.0 - clamp(s, 0.0, 0.7));
}

// How much of its area a place `dd` square metres (at one metre) off counts
// with `sky` of the picture sky.
float far_share(float dd, float sky) {
    float room = clamp(MOST_AREA / max(dd, 1e-3), FAR_LEAST, 1.0);
    return lerp(room, 1.0, saturate(sky / OUTDOORS));
}

// Bits for the parts of a half circle between `a` and `b` (0..1).
uint parts_between(float a, float b) {
    uint from = uint(clamp(min(a, b) * float(NEAR_PARTS) + 0.5, 0.0, float(NEAR_PARTS)));
    uint to = uint(clamp(max(a, b) * float(NEAR_PARTS) + 0.5, 0.0, float(NEAR_PARTS)));
    if (to <= from) {
        return 0u;
    }
    uint many = to - from;
    return (many >= 32u ? 0xffffffffu : ((1u << many) - 1u)) << from;
}

// The light a point gets by direction.
struct Around {
    float whole;
    float3 toward;
    float3 light;
    float3 red;
    float3 green;
    float3 blue;
    [mutating] void add(float w, float3 dir, float3 L) {
        float3 wdir = dir * w;
        whole += w;
        toward += wdir;
        light += w * L;
        red += L.x * wdir;
        green += L.y * wdir;
        blue += L.z * wdir;
    }
};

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
