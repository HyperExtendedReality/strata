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
groupshared float3 sh_col[100];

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

float guide_weight_preloaded(float3 aa, float3 na, uint idx_b) {
    float w = 1.0;
    if (pc.albedo_addr != 0ul) {
        float3 ab = ((float4 *)pc.albedo_addr)[idx_b].xyz;
        float3 d = aa - ab;
        w *= exp2(-dot(d, d) * 25.968511);
    }
    if (pc.normal_addr != 0ul) {
        float3 nb = ((float4 *)pc.normal_addr)[idx_b].xyz;
        float nd = max(dot(na, nb), 0.0);
        float nd2 = nd * nd;
        float nd4 = nd2 * nd2;
        float nd8 = nd4 * nd4;
        w *= nd8 * nd8;
    }
    return w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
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
        uint lanes = WaveGetLaneCount();
        float2 wsum_v = WaveActiveSum(float2(sum_log, count));
        if (lanes < 64u) {
            if (WaveIsFirstLane()) {
                exp_sums[gi / lanes] = wsum_v;
            }
            GroupMemoryBarrierWithGroupSync();
            if (gi == 0u) {
                wsum_v = float2(0.0, 0.0);
                uint waves = 64u / lanes;
                for (uint w = 0u; w < waves; ++w) {
                    wsum_v += exp_sums[w];
                }
            }
        }
        if (gi == 0u) {
            float avg = wsum_v.y > 0.0 ? exp2(wsum_v.x / wsum_v.y) : 0.18;
            float scale = ((pc.flags & 4u) != 0u) ? clamp(0.18 / max(avg, 1e-4), 0.01, 100.0) : max(pc.exposure, 1e-4);
            scratch[0] = float4(scale, 1.0 / scale, avg, wsum_v.y);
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
        float3 c_albedo = (pc.albedo_addr != 0ul) ? ((float4 *)pc.albedo_addr)[c_idx].xyz : float3(0.0, 0.0, 0.0);
        float3 c_normal = (pc.normal_addr != 0ul) ? ((float4 *)pc.normal_addr)[c_idx].xyz : float3(0.0, 0.0, 1.0);
        float3 acc = float3(0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (int dy = -1; dy <= 2; ++dy) {
            for (int dx = -1; dx <= 2; ++dx) {
                int2 q = clamp(base + int2(dx, dy), int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
                uint q_idx = uint(q.y) * pc.width + uint(q.x);
                float3 c = to_linear(scrub(color[q_idx].xyz), pc.flags) * exp_scale;
                float gw = guide_weight_preloaded(c_albedo, c_normal, q_idx);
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
    if (pc.output_addr == 0ul) {
        return;
    }
    int2 tile0 = int2(gid.xy * 8u) - int2(1, 1);
    for (uint t = gi; t < 100u; t += 64u) {
        int2 q = clamp(tile0 + int2(int(t % 10u), int(t / 10u)), int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
        uint q_idx = uint(q.y) * pc.width + uint(q.x);
        sh_col[t] = to_linear(scrub(color[q_idx].xyz), pc.flags) * exp_scale;
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= pc.width || dtid.y >= pc.height) {
        return;
    }
    uint idx = dtid.y * pc.width + dtid.x;
    float4 src = color[idx];
    float3 c_albedo = (pc.albedo_addr != 0ul) ? ((float4 *)pc.albedo_addr)[idx].xyz : float3(0.0, 0.0, 0.0);
    float3 c_normal = (pc.normal_addr != 0ul) ? ((float4 *)pc.normal_addr)[idx].xyz : float3(0.0, 0.0, 1.0);

    // Skip-connection local 3x3 guide-weighted filter.
    float3 fine = float3(0.0, 0.0, 0.0);
    float fw = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        uint row = uint(int(gtid.y) + 1 + dy) * 10u;
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(int2(dtid.xy) + int2(dx, dy), int2(0, 0), int2(int(pc.width) - 1, int(pc.height) - 1));
            uint q_idx = uint(q.y) * pc.width + uint(q.x);
            float3 c = sh_col[row + uint(int(gtid.x) + 1 + dx)];
            float w = guide_weight_preloaded(c_albedo, c_normal, q_idx) * ((dx == 0 && dy == 0) ? 2.0 : 1.0);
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
