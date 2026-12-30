// 9-tap (3x3) FidelityFX Contrast-Adaptive Sharpening (CAS) with hue-preserving < 0.28 shadow lift.

struct Cas9TapPush {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t width;
    uint32_t height;
    float sharpness;
    float shadow_lift;
};

[[vk::push_constant]]
ConstantBuffer<Cas9TapPush> pc;

groupshared uint sh_cas[100];

float3 unpack_rgb(uint32_t p) {
    return float3(
        float(p & 0xffu) / 255.0,
        float((p >> 8u) & 0xffu) / 255.0,
        float((p >> 16u) & 0xffu) / 255.0
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    if (pc.width == 0u || pc.height == 0u || pc.src_addr == 0ul || pc.dst_addr == 0ul) {
        return;
    }
    int w = int(pc.width);
    int h = int(pc.height);
    uint32_t *src = (uint32_t *)pc.src_addr;
    uint32_t *dst = (uint32_t *)pc.dst_addr;

    // Cooperatively load the 10x10 clamped tile into LDS before returning OOB lanes.
    int2 tile0 = int2(gid.xy * 8u) - int2(1, 1);
    for (uint t = gi; t < 100u; t += 64u) {
        int tx = clamp(tile0.x + int(t % 10u), 0, w - 1);
        int ty = clamp(tile0.y + int(t / 10u), 0, h - 1);
        sh_cas[t] = src[uint(ty) * pc.width + uint(tx)];
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= pc.width || dtid.y >= pc.height) {
        return;
    }
    uint row = gtid.y * 10u;
    uint col = gtid.x;

    // 3x3 neighborhood from LDS:
    // a b c
    // d e f
    // g h i
    uint32_t p_e = sh_cas[row + 10u + col + 1u];
    float3 a = unpack_rgb(sh_cas[row + col]);
    float3 b = unpack_rgb(sh_cas[row + col + 1u]);
    float3 c = unpack_rgb(sh_cas[row + col + 2u]);
    float3 d = unpack_rgb(sh_cas[row + 10u + col]);
    float3 e = unpack_rgb(p_e);
    float3 f = unpack_rgb(sh_cas[row + 10u + col + 2u]);
    float3 g = unpack_rgb(sh_cas[row + 20u + col]);
    float3 h_px = unpack_rgb(sh_cas[row + 20u + col + 1u]);
    float3 i_px = unpack_rgb(sh_cas[row + 20u + col + 2u]);

    // Soft min and max across cross + corners (9-tap FidelityFX CAS).
    float3 mn = min(min(min(d, e), min(f, b)), h_px);
    float3 mn2 = min(mn, min(min(a, c), min(g, i_px)));
    mn += mn2;

    float3 mx = max(max(max(d, e), max(f, b)), h_px);
    float3 mx2 = max(mx, max(max(a, c), max(g, i_px)));
    mx += mx2;

    float3 rcp_mx = 1.0 / max(mx, float3(1e-5, 1e-5, 1e-5));
    float3 amp = clamp(min(mn, 2.0 - mx) * rcp_mx, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    amp = sqrt(amp);

    float sharpness = isfinite(pc.sharpness) ? clamp(pc.sharpness, 0.0, 1.0) : 0.0;
    float peak = -1.0 / lerp(8.0, 5.0, sharpness);
    float3 w_cas = amp * peak;
    float3 rcp_w = 1.0 / max(1.0 + 4.0 * w_cas, float3(1e-5, 1e-5, 1e-5));
    float3 out_rgb = clamp((b * w_cas + d * w_cas + f * w_cas + h_px * w_cas + e) * rcp_w,
                           float3(0.0, 0.0, 0.0),
                           float3(1.0, 1.0, 1.0));

    // Hue-preserving shadow lift clamped strictly below 0.28.
    float lift = isfinite(pc.shadow_lift) ? clamp(pc.shadow_lift, 0.0, 0.27) : 0.0;
    if (lift > 0.0) {
        float luma = max(0.2126 * out_rgb.x + 0.7152 * out_rgb.y + 0.0722 * out_rgb.z, 1e-5);
        float target = luma + lift * max(1.0 - luma, 0.0);
        out_rgb = clamp(out_rgb * (target / luma), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }

    uint32_t orig_a = p_e & 0xff000000u;
    uint32_t r8 = uint32_t(round(out_rgb.x * 255.0));
    uint32_t g8 = uint32_t(round(out_rgb.y * 255.0));
    uint32_t b8 = uint32_t(round(out_rgb.z * 255.0));
    dst[dtid.y * pc.width + dtid.x] = orig_a | (b8 << 16u) | (g8 << 8u) | r8;
}
