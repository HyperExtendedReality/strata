// Round-to-nearest-even D24_UNORM_S8_UINT <-> D32_SFLOAT_S8_UINT compute conversion
// for AMD/RADV GPUs that emulate D24S8 on D32S8.

struct Depth24ConvertPush {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t count;
    uint32_t direction; // 0 = D24S8 -> D32F+S8, 1 = D32F+S8 -> D24S8
};

[[vk::push_constant]]
ConstantBuffer<Depth24ConvertPush> pc;

static const float D24_MAX = 16777215.0; // (1 << 24) - 1

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint32_t idx = dtid.x;
    if (idx >= pc.count || pc.src_addr == 0ul || pc.dst_addr == 0ul) {
        return;
    }
    if (pc.direction == 0u) {
        uint32_t packed = ((uint32_t *)pc.src_addr)[idx];
        uint32_t d24 = packed & 0x00FFFFFFu;
        uint32_t s8 = (packed >> 24) & 0xFFu;
        // IEEE-754 division by D24_MAX is correctly rounded in float32, preserving
        // exact 24-bit UNORM round-trip for EQUAL depth tests.
        float df = float(d24) / D24_MAX;
        uint32_t *dst = (uint32_t *)pc.dst_addr;
        dst[idx * 2u] = asuint(df);
        dst[idx * 2u + 1u] = s8;
    } else {
        uint32_t *src = (uint32_t *)pc.src_addr;
        float raw_df = asfloat(src[idx * 2u]);
        // Guard NaN before clamp (SPIR-V FClamp is undefined on NaN).
        float df = isnan(raw_df) ? 0.0 : clamp(raw_df, 0.0, 1.0);
        uint32_t s8 = src[idx * 2u + 1u] & 0xFFu;
        // Round-to-nearest-even to 24-bit UNORM.
        float scaled = df * D24_MAX;
        uint32_t d24 = min(uint32_t(round(scaled)), 0x00FFFFFFu);
        ((uint32_t *)pc.dst_addr)[idx] = d24 | (s8 << 24);
    }
}
