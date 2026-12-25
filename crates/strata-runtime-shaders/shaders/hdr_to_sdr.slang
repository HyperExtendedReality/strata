// HDR10 (BT.2020/PQ) or scRGB to BT.709 with a luminance-preserving shoulder.
struct Push {
    uint64_t src;
    uint64_t dst;
    uint2 extent;
    uint source_format;
    uint encode_srgb;
};

[[vk::push_constant]] ConstantBuffer<Push> pc;

float3 pq_nits(float3 pq) {
    const float m1 = 2610.0 / 16384.0;
    const float m2 = 2523.0 / 32.0;
    const float c1 = 3424.0 / 4096.0;
    const float c2 = 2413.0 / 128.0;
    const float c3 = 2392.0 / 128.0;
    float3 pq_c = clamp(pq, 0.0, 1.0);
    // Avoid pow(0, y), which is undefined in SPIR-V on AMD/RADV/Intel.
    float3 p = select(pq_c > 0.0, pow(max(pq_c, 1e-7), 1.0 / m2), 0.0);
    float3 num = max(p - c1, 0.0);
    float3 den = max(c2 - c3 * p, 1e-6);
    return 10000.0 * select(num > 0.0, pow(max(num / den, 1e-7), 1.0 / m1), 0.0);
}

float3 rec2020_to_rec709(float3 c) {
    return float3(dot(c, float3(1.660491, -0.587641, -0.072850)),
                  dot(c, float3(-0.124550, 1.132900, -0.008349)),
                  dot(c, float3(-0.018151, -0.100579, 1.118730)));
}

float3 srgb(float3 c) {
    return select(c <= 0.0031308, 12.92 * c, 1.055 * pow(max(c, 1e-7), 1.0 / 2.4) - 0.055);
}

[numthreads(8, 8, 1)]
[shader("compute")]
void main(uint3 tid : SV_DispatchThreadID) {
    if (any(tid.xy >= pc.extent) || pc.src == 0ul || pc.dst == 0ul) return;
    uint pixel = tid.y * pc.extent.x + tid.x;
    uint* src = (uint*)pc.src;
    float3 nits;
    if (pc.source_format == 2u) {
        uint rg = src[2u * pixel];
        uint ba = src[2u * pixel + 1u];
        nits = 80.0 * float3(f16tof32(rg & 65535u), f16tof32(rg >> 16), f16tof32(ba & 65535u));
        nits = select(isfinite(nits), nits, 0.0);
    } else {
        uint p = src[pixel];
        float3 code = float3(p & 1023u, (p >> 10) & 1023u, (p >> 20) & 1023u) / 1023.0;
        if (pc.source_format == 1u) code = code.bgr;
        nits = rec2020_to_rec709(pq_nits(code));
    }
    float3 c = nits / 203.0;
    float luminance = dot(c, float3(0.2126, 0.7152, 0.0722));
    const float knee = 0.75;
    if (luminance > knee) {
        float above = luminance - knee;
        c *= (knee + above / (1.0 + above / (1.0 - knee))) / luminance;
    }
    c = saturate(c);
    if (pc.encode_srgb != 0u) c = srgb(c);
    uint3 rgb = uint3(round(saturate(c) * 255.0));
    ((uint*)pc.dst)[pixel] = rgb.r | (rgb.g << 8) | (rgb.b << 16) | 0xff000000u;
}
