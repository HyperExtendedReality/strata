// Zero-history bilinear debug upscaler over RGBA8 BDA buffers
// for deterministic `upscaler-check --validate` NaN-free verification.

struct BilinearPush {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
};

[[vk::push_constant]]
ConstantBuffer<BilinearPush> pc;

float4 unpack_rgba8(uint32_t p) {
    return float4(
        float(p & 0xFFu),
        float((p >> 8) & 0xFFu),
        float((p >> 16) & 0xFFu),
        float((p >> 24) & 0xFFu)
    ) * (1.0 / 255.0);
}

uint32_t pack_rgba8(float4 c) {
    float4 s = clamp(c, float4(0.0, 0.0, 0.0, 0.0), float4(1.0, 1.0, 1.0, 1.0)) * 255.0 + 0.5;
    return uint32_t(s.x) | (uint32_t(s.y) << 8) | (uint32_t(s.z) << 16) | (uint32_t(s.w) << 24);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.dst_w || dtid.y >= pc.dst_h ||
        pc.src_w == 0u || pc.src_h == 0u ||
        pc.src_addr == 0ul || pc.dst_addr == 0ul) {
        return;
    }
    float u = (float(dtid.x) + 0.5) * float(pc.src_w) / float(pc.dst_w) - 0.5;
    float v = (float(dtid.y) + 0.5) * float(pc.src_h) / float(pc.dst_h) - 0.5;
    int x0 = clamp(int(floor(u)), 0, int(pc.src_w) - 1);
    int y0 = clamp(int(floor(v)), 0, int(pc.src_h) - 1);
    int x1 = min(x0 + 1, int(pc.src_w) - 1);
    int y1 = min(y0 + 1, int(pc.src_h) - 1);
    float fx = saturate(u - float(x0));
    float fy = saturate(v - float(y0));
    uint32_t *src = (uint32_t *)pc.src_addr;
    float4 c00 = unpack_rgba8(src[uint32_t(y0) * pc.src_w + uint32_t(x0)]);
    float4 c10 = unpack_rgba8(src[uint32_t(y0) * pc.src_w + uint32_t(x1)]);
    float4 c01 = unpack_rgba8(src[uint32_t(y1) * pc.src_w + uint32_t(x0)]);
    float4 c11 = unpack_rgba8(src[uint32_t(y1) * pc.src_w + uint32_t(x1)]);
    float4 res = lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
    ((uint32_t *)pc.dst_addr)[dtid.y * pc.dst_w + dtid.x] = pack_rgba8(res);
}
