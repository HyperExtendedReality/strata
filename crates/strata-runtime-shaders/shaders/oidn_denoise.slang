// Fused U-Net GPU Denoiser (vk_oidn-style BDA compute kernel, Slang -> SPIR-V 1.6).
//
// Mode 0 = AUTO_EXPOSURE : Parallel log-luminance reduction -> writes exposure scale to scratch[0].
// Mode 1 = FUSED_ENCODE  : Fused 3x3 guide-aware edge-stopping conv + ReLU + 2x2 downsample.
// Mode 2 = FUSED_DECODE  : Fused sub-pixel upsample + skip concat + residual reconstruction.

struct OidnDenoisePush {
    uint64_t color_addr;   // 0  : RGBA32F noisy input
    uint64_t output_addr;  // 8  : RGBA32F denoised output
    uint64_t albedo_addr;  // 16 : optional RGBA32F albedo guide (0 = none)
    uint64_t normal_addr;  // 24 : optional RGBA32F normal guide (0 = none)
    uint64_t scratch_addr; // 32 : [0] = auto-exposure float4, [1..] = half-res encoded features
    uint32_t width;        // 40
    uint32_t height;       // 44
    uint32_t mode;         // 48 : 0=auto_exposure, 1=fused_encode, 2=fused_decode
    uint32_t flags;        // 52 : bit0=hdr, bit1=srgb, bit2=auto_exposure
    float exposure;        // 56 : manual exposure multiplier when auto_exposure=0
    float strength;        // 60 : filter strength (0..1)
};

[[vk::push_constant]]
ConstantBuffer<OidnDenoisePush> pc;

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
groupshared float2 exp_sums[64];

float3 scrub(float3 c) {
    return float3(
        (isnan(c.x) || isinf(c.x)) ? 0.0 : max(c.x, 0.0),
        (isnan(c.y) || isinf(c.y)) ? 0.0 : max(c.y, 0.0),
        (isnan(c.z) || isinf(c.z)) ? 0.0 : max(c.z, 0.0)
    );
}

float3 to_linear(float3 c, uint flags) {
    if ((flags & 2u) != 0u) {
        return pow(max(c, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
    }
    return c;
}

float3 from_linear(float3 c, uint flags) {
    if ((flags & 2u) != 0u) {
        return pow(max(c, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    }
    return c;
}

float guide_weight(uint idx_a, uint idx_b) {
    float w = 1.0;
    if (pc.albedo_addr != 0ul) {
        float3 aa = ((float4 *)pc.albedo_addr)[idx_a].xyz;
        float3 ab = ((float4 *)pc.albedo_addr)[idx_b].xyz;
        float3 d = aa - ab;
        w *= exp(-dot(d, d) * 18.0);
    }
    if (pc.normal_addr != 0ul) {
        float3 na = ((float4 *)pc.normal_addr)[idx_a].xyz;
        float3 nb = ((float4 *)pc.normal_addr)[idx_b].xyz;
        float nd = max(dot(na, nb), 0.0);
        w *= pow(nd, 16.0);
    }
    return w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    if (pc.color_addr == 0ul || pc.scratch_addr == 0ul || pc.width == 0u || pc.height == 0u) {
        return;
    }
    float4 *color = (float4 *)pc.color_addr;
    float4 *scratch = (float4 *)pc.scratch_addr;

    if (pc.mode == 0u) {
        // AUTO_EXPOSURE: 1 group samples a 64-point stride grid for log-average luminance.
        uint total = pc.width * pc.height;
        uint stride = max(total / 256u, 1u);
        float sum_log = 0.0;
        float count = 0.0;
        for (uint i = gi * stride; i < total; i += 64u * stride) {
            float3 c = to_linear(scrub(color[i].xyz), pc.flags);
            float l = dot(c, LUMA);
            if (l > 1e-4) {
                sum_log += log2(l);
                count += 1.0;
            }
        }
        exp_sums[gi] = float2(sum_log, count);
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (gi < s) {
                exp_sums[gi] += exp_sums[gi + s];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (gi == 0u) {
            float avg = exp_sums[0].y > 0.0 ? exp2(exp_sums[0].x / exp_sums[0].y) : 0.18;
            float scale = ((pc.flags & 4u) != 0u) ? clamp(0.18 / max(avg, 1e-4), 0.01, 100.0) : max(pc.exposure, 1e-4);
            scratch[0] = float4(scale, 1.0 / scale, avg, exp_sums[0].y);
        }
        return;
    }

    float exp_scale = ((pc.flags & 4u) != 0u) ? scratch[0].x : max(pc.exposure, 1e-4);
    float inv_scale = 1.0 / max(exp_scale, 1e-5);
    uint hw = max((pc.width + 1u) / 2u, 1u);
    uint hh = max((pc.height + 1u) / 2u, 1u);

    if (pc.mode == 1u) {
        // FUSED_ENCODE: 2x2 pooled guide-aware 3x3 conv + ReLU into scratch[1..].
        if (dtid.x >= hw || dtid.y >= hh) {
            return;
        }
        int2 base = int2(dtid.xy) * 2;
        uint c_idx = uint(min(base.y, int(pc.height) - 1)) * pc.width + uint(min(base.x, int(pc.width) - 1));
        float3 acc = float3(0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (int dy = -1; dy <= 2; ++dy) {
            for (int dx = -1; dx <= 2; ++dx) {
                int2 q = clamp(base + int2(dx, dy), int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
                uint q_idx = uint(q.y) * pc.width + uint(q.x);
                float3 c = to_linear(scrub(color[q_idx].xyz), pc.flags) * exp_scale;
                float gw = guide_weight(c_idx, q_idx);
                float sw = (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) ? 1.0 : 0.5;
                float w = gw * sw;
                acc += max(c, float3(0.0, 0.0, 0.0)) * w;
                wsum += w;
            }
        }
        scratch[1u + dtid.y * hw + dtid.x] = float4(acc / max(wsum, 1e-5), 1.0);
        return;
    }

    // Mode 2: FUSED_DECODE — sub-pixel upsample + skip concat + bilateral residual.
    if (dtid.x >= pc.width || dtid.y >= pc.height || pc.output_addr == 0ul) {
        return;
    }
    uint idx = dtid.y * pc.width + dtid.x;
    float4 src = color[idx];
    float3 center = to_linear(scrub(src.xyz), pc.flags) * exp_scale;

    // Skip-connection local 3x3 guide-weighted filter.
    float3 fine = float3(0.0, 0.0, 0.0);
    float fw = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(int2(dtid.xy) + int2(dx, dy), int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
            uint q_idx = uint(q.y) * pc.width + uint(q.x);
            float3 c = to_linear(scrub(color[q_idx].xyz), pc.flags) * exp_scale;
            float w = guide_weight(idx, q_idx) * ((dx == 0 && dy == 0) ? 2.0 : 1.0);
            fine += c * w;
            fw += w;
        }
    }
    fine /= max(fw, 1e-5);

    // Bilinear upsample of encoded coarse level.
    float2 uv = (float2(dtid.xy) + 0.5) * 0.5 - 0.5;
    int2 g0 = int2(floor(uv));
    float2 f = uv - float2(g0);
    float3 coarse = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 4; ++k) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(hw) - 1, int(hh) - 1));
        float w = ((k & 1) != 0 ? f.x : (1.0 - f.x)) * ((k >> 1) != 0 ? f.y : (1.0 - f.y));
        coarse += scratch[1u + uint(q.y) * hw + uint(q.x)].xyz * w;
    }

    float3 blended = lerp(fine, coarse, clamp(pc.strength * 0.5, 0.0, 0.85));
    float3 out_c = from_linear(max(blended * inv_scale, float3(0.0, 0.0, 0.0)), pc.flags);
    ((float4 *)pc.output_addr)[idx] = float4(out_c, src.w);
}
