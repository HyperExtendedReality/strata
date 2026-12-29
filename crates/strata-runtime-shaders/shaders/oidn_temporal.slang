// OIDN 3-inspired Kernel-Prediction Temporal Denoiser & 1x-3x Joint Supersampler
// with temporal shading-gradient confidence (Remedy LrgLw8mgffo).

struct OidnTemporalPush {
    uint64_t color_addr;   // 0  : RGBA32F noisy input (in_w x in_h)
    uint64_t output_addr;  // 8  : RGBA32F denoised + supersampled output (out_w x out_h)
    uint64_t history_addr; // 16 : RGBA32F previous frame output (out_w x out_h; 0 = reset)
    uint64_t motion_addr;  // 24 : float2 motion vectors in output UV space (0 = zero motion)
    uint64_t depth_addr;   // 32 : optional R32F depth (0 = none)
    uint64_t albedo_addr;  // 40 : optional RGBA32F albedo guide (0 = none)
    uint32_t in_w;         // 48
    uint32_t in_h;         // 52
    uint32_t out_w;        // 56
    uint32_t out_h;        // 60
    float exposure;        // 64
    uint32_t reset;        // 68 : 1 = discard history
};

[[vk::push_constant]]
ConstantBuffer<OidnTemporalPush> pc;

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

float3 scrub(float3 c) {
    return float3(
        (isnan(c.x) || isinf(c.x)) ? 0.0 : max(c.x, 0.0),
        (isnan(c.y) || isinf(c.y)) ? 0.0 : max(c.y, 0.0),
        (isnan(c.z) || isinf(c.z)) ? 0.0 : max(c.z, 0.0)
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= pc.out_w || dtid.y >= pc.out_h || pc.color_addr == 0ul || pc.output_addr == 0ul) {
        return;
    }
    float4 *color = (float4 *)pc.color_addr;
    float2 out_uv = (float2(dtid.xy) + 0.5) / float2(pc.out_w, pc.out_h);
    float2 in_pos = out_uv * float2(pc.in_w, pc.in_h) - 0.5;
    int2 center_i = clamp(int2(round(in_pos)), int2(0, 0), int2(int(pc.in_w) - 1, int(pc.in_h) - 1));
    uint c_idx = uint(center_i.y) * pc.in_w + uint(center_i.x);
    float c_depth = (pc.depth_addr != 0ul) ? ((float *)pc.depth_addr)[c_idx] : 0.0;
    float3 c_albedo = (pc.albedo_addr != 0ul) ? ((float4 *)pc.albedo_addr)[c_idx].xyz : float3(1.0, 1.0, 1.0);

    // 3x3 kernel-prediction spatial reconstruction + variance bounds.
    float3 sum = float3(0.0, 0.0, 0.0);
    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(center_i + int2(dx, dy), int2(0, 0), int2(int(pc.in_w) - 1, int(pc.in_h) - 1));
            uint q_idx = uint(q.y) * pc.in_w + uint(q.x);
            float3 sample_c = scrub(color[q_idx].xyz);
            float2 dxy = float2(q) - in_pos;
            float neg_e = dot(dxy, dxy) * 1.25;
            if (pc.depth_addr != 0ul) {
                float qd = ((float *)pc.depth_addr)[q_idx];
                neg_e += abs(qd - c_depth) * 32.0;
            }
            if (pc.albedo_addr != 0ul) {
                float3 qa = ((float4 *)pc.albedo_addr)[q_idx].xyz - c_albedo;
                neg_e += dot(qa, qa) * 16.0;
            }
            float w = exp2(-neg_e * 1.44269504);
            sum += sample_c * w;
            wsum += w;
            m1 += sample_c;
            m2 += sample_c * sample_c;
        }
    }
    float3 spatial = sum / max(wsum, 1e-5);
    float3 mean = m1 / 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - mean * mean, float3(0.0, 0.0, 0.0)));
    float3 box_lo = max(mean - 1.5 * sigma, float3(0.0, 0.0, 0.0));
    float3 box_hi = mean + 1.5 * sigma;

    float3 result = spatial;
    if (pc.reset == 0u && pc.history_addr != 0ul) {
        float2 mv = (pc.motion_addr != 0ul) ? ((float2 *)pc.motion_addr)[c_idx] : float2(0.0, 0.0);
        float2 prev_uv = out_uv - mv;
        if (all(prev_uv >= 0.0) && all(prev_uv <= 1.0)) {
            int2 prev_p = clamp(int2(prev_uv * float2(pc.out_w, pc.out_h)), int2(0, 0), int2(int(pc.out_w) - 1, int(pc.out_h) - 1));
            float3 hist = scrub(((float4 *)pc.history_addr)[uint(prev_p.y) * pc.out_w + uint(prev_p.x)].xyz);
            float3 clamped_hist = clamp(hist, box_lo, box_hi);
            // Temporal shading-gradient confidence: shorten history on rapid lighting shifts.
            float l_now = dot(spatial, LUMA);
            float l_prev = dot(clamped_hist, LUMA);
            float grad = abs(l_now - l_prev) / max(max(l_now, l_prev), 1e-3);
            float alpha = lerp(0.12, 0.65, saturate(grad * 2.0));
            result = lerp(clamped_hist, spatial, alpha);
        }
    }
    ((float4 *)pc.output_addr)[dtid.y * pc.out_w + dtid.x] = float4(result, 1.0);
}
