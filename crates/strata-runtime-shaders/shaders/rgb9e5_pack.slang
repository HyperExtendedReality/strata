// Compute FP16/RGBA32F -> R9G9B9E5_UFLOAT_PACK32 (R32_UINT) packer for UAV stores
// when typed RGB9E5 storage images are unsupported.

struct Rgb9e5PackPush {
    uint64_t src_rgba32f_addr;
    uint64_t dst_r32u_addr;
    uint32_t count;
    uint32_t _pad;
};

[[vk::push_constant]]
ConstantBuffer<Rgb9e5PackPush> pc;

uint32_t pack_rgb9e5(float3 rgb) {
    // Guard NaN before clamp (SPIR-V FClamp is undefined on NaN); +/-Inf clamp cleanly.
    float3 safe_rgb = float3(
        isnan(rgb.x) ? 0.0 : rgb.x,
        isnan(rgb.y) ? 0.0 : rgb.y,
        isnan(rgb.z) ? 0.0 : rgb.z
    );
    float3 c = clamp(safe_rgb, float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
    float max_c = max(c.x, max(c.y, c.z));
    int exp_shared = max(-16, int(floor(log2(max(max_c, 1e-30)))) + 1 + 15);
    exp_shared = clamp(exp_shared, 0, 31);
    float denom = exp2(float(exp_shared - 15 - 9));
    uint32_t max_m = uint32_t(floor(max_c / denom + 0.5));
    if (max_m == 512u && exp_shared < 31) {
        exp_shared += 1;
        denom *= 2.0;
    }
    uint32_t rm = min(uint32_t(floor(c.x / denom + 0.5)), 511u);
    uint32_t gm = min(uint32_t(floor(c.y / denom + 0.5)), 511u);
    uint32_t bm = min(uint32_t(floor(c.z / denom + 0.5)), 511u);
    return rm | (gm << 9) | (bm << 18) | (uint32_t(exp_shared) << 27);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint32_t idx = dtid.x;
    if (idx >= pc.count || pc.src_rgba32f_addr == 0ul || pc.dst_r32u_addr == 0ul) {
        return;
    }
    float4 px = ((float4 *)pc.src_rgba32f_addr)[idx];
    ((uint32_t *)pc.dst_r32u_addr)[idx] = pack_rgb9e5(px.xyz);
}
