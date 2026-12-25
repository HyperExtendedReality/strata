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

float3 load_rgb(uint32_t *buf, int x, int y, int w, int h) {
    int cx = clamp(x, 0, max(w - 1, 0));
    int cy = clamp(y, 0, max(h - 1, 0));
    uint32_t p = buf[cy * w + cx];
    return float3(
        float(p & 0xffu) / 255.0,
        float((p >> 8u) & 0xffu) / 255.0,
        float((p >> 16u) & 0xffu) / 255.0
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (pc.width == 0u || pc.height == 0u || dtid.x >= pc.width || dtid.y >= pc.height || pc.src_addr == 0ul || pc.dst_addr == 0ul) {
        return;
    }
    int w = int(pc.width);
    int h = int(pc.height);
    int x = int(dtid.x);
    int y = int(dtid.y);
    uint32_t *src = (uint32_t *)pc.src_addr;
    uint32_t *dst = (uint32_t *)pc.dst_addr;

    // 3x3 neighborhood:
    // a b c
    // d e f
    // g h i
    float3 a = load_rgb(src, x - 1, y - 1, w, h);
    float3 b = load_rgb(src, x,     y - 1, w, h);
    float3 c = load_rgb(src, x + 1, y - 1, w, h);
    float3 d = load_rgb(src, x - 1, y,     w, h);
    float3 e = load_rgb(src, x,     y,     w, h);
    float3 f = load_rgb(src, x + 1, y,     w, h);
    float3 g = load_rgb(src, x - 1, y + 1, w, h);
    float3 h_px = load_rgb(src, x,  y + 1, w, h);
    float3 i_px = load_rgb(src, x + 1, y + 1, w, h);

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

    uint32_t orig_a = src[y * w + x] & 0xff000000u;
    uint32_t r8 = uint32_t(round(out_rgb.x * 255.0));
    uint32_t g8 = uint32_t(round(out_rgb.y * 255.0));
    uint32_t b8 = uint32_t(round(out_rgb.z * 255.0));
    dst[y * w + x] = orig_a | (b8 << 16u) | (g8 << 8u) | r8;
}
