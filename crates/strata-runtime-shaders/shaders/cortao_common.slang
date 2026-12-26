// What `cortao.slang` leaves for RAISE (`ambient_fallback.slang`): a word for every other pixel, its
// open share and the way most of what it is open to is.

// The table first: 24 x 24 ways (a sphere laid flat) of 16 sizes, two of 16 bits a word.
static const uint TABLE_WAYS = 24u;
static const uint TABLE_SIZES = 16u;
static const uint LOOKED_AT = TABLE_WAYS * TABLE_WAYS * TABLE_SIZES / 2u;

uint *words() { return (uint *)pc.store_addr; }

// It looks from every other pixel both ways.
uint2 looked_size() { return uint2(pc.width + 1u, pc.height + 1u) >> 1; }
uint pixels() { return looked_size().x * looked_size().y; }
uint depth_at(uint2 p) { return LOOKED_AT + 2u * pixels() + p.y * looked_size().x + p.x; }

float3 place_of(uint2 pixel, float z) {
    float2 size = float2(pc.width, pc.height);
    float2 q = (float2(pixel) + 0.5) / size * 2.0 - 1.0;
    float ty = max(pc.tan_y, 1e-4);
    return float3(q.x * ty * size.x / max(size.y, 1.0) * z, -q.y * ty * z, z);
}

// The upper 22 bits a depth, the lower ten a facing; 0 is the sky.
float depth_of(uint v) { return asfloat(v & ~1023u); }

float3 faces_of(uint v) {
    float2 e = (float2(float(v & 31u), float((v >> 5) & 31u)) + 0.5) / 16.0 - 1.0;
    float z = max(1.0 - dot(e, e), 0.0);
    return float3(e * 2.0 * sqrt(z), 1.0 - 2.0 * z);
}

uint pack_open(float open, float3 n) {
    float3 a = n / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 e = a.z >= 0.0 ? a.xy : (1.0 - abs(a.yx)) * float2(a.x >= 0.0 ? 1.0 : -1.0, a.y >= 0.0 ? 1.0 : -1.0);
    uint2 q = uint2(clamp(e * 0.5 + 0.5, 0.0, 1.0) * 4095.0 + 0.5);
    return uint(saturate(open) * 255.0 + 0.5) | (q.x << 8) | (q.y << 20);
}

// xyz the way, w the open share.
float4 unpack_open(uint v) {
    float2 e = float2(float((v >> 8) & 4095u), float(v >> 20)) / 4095.0 * 2.0 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return float4(normalize(n), float(v & 255u) / 255.0);
}

// The same for any pixel, at `c` facing `n`: of those looked from around it, the ones on its surface.
float4 open_at(uint2 p, float3 c, float3 n) {
    float2 f = float2(p & 1u) * 0.5;
    float near_ = rcp(0.004 * c.z + 0.004);
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    float whole = 0.0;
    float4 nearest = float4(n, 1.0);
    float best = 1e9;
    for (uint k = 0u; k < 4u; ++k) {
        uint2 on = uint2(k & 1u, k >> 1);
        if (any(on > (p & 1u))) {
            continue;
        }
        uint2 q = min((p >> 1) + on, looked_size() - 1u);
        uint there = words()[depth_at(q)];
        if (there == 0u) {
            continue;
        }
        float4 o = unpack_open(words()[LOOKED_AT + q.y * looked_size().x + q.x]);
        float off = abs(dot(place_of(q * 2u, depth_of(there)) - c, n)) * near_;
        if (off < best) {
            best = off;
            nearest = o;
        }
        float w = exp2(-off * off) + 1e-3;
        sum += w * o;
        whole += w;
    }
    // On no surface looked from: the nearest one's.
    return whole > 0.02 ? float4(normalize(sum.xyz + n * 1e-3), sum.w / whole) : nearest;
}
