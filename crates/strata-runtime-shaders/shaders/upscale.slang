// Vendor-neutral spatial upscaler over packed RGBA8 BDA buffers.
//
// `easu`: an edge-adaptive 4x4 reconstruction. Each output pixel's kernel is a
// separable cubic window stretched along the local edge (from the luma
// gradient of the nearest 2x2) and narrowed across it, then clamped to the
// colour range of that 2x2 so edges do not ring.
// `rcas`: contrast-limited sharpening on a 5-tap cross, the negative lobe
// limited so no channel leaves [min, max] of its neighbourhood.
// Strata's own implementation (no third-party shader code). Included by
// upscale_easu.slang and upscale_rcas.slang, one entry point each.

struct UpscalePush {
    uint64_t src;
    uint64_t dst;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    float sharpness; // rcas: 0 = off .. 1 = strongest
    uint32_t _pad;
};

[[vk::push_constant]]
ConstantBuffer<UpscalePush> pc;

float4 unpack(uint v) {
    return float4(float(v & 0xffu), float((v >> 8) & 0xffu), float((v >> 16) & 0xffu),
                  float(v >> 24)) * (1.0 / 255.0);
}

uint pack(float4 c) {
    uint4 u = uint4(round(saturate(c) * 255.0));
    return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
}

float4 src_at(int x, int y) {
    x = clamp(x, 0, max(int(pc.src_w) - 1, 0));
    y = clamp(y, 0, max(int(pc.src_h) - 1, 0));
    uint *s = (uint *)pc.src;
    return unpack(s[uint(y) * pc.src_w + uint(x)]);
}

float luma(float4 c) {
    return dot(c.rgb, float3(0.299, 0.587, 0.114));
}

// Cubic window with a negative lobe (Catmull-Rom shape), support |t| < 2.
float cubic(float t) {
    t = abs(t);
    if (t < 1.0) {
        return 1.5 * t * t * t - 2.5 * t * t + 1.0;
    }
    if (t < 2.0) {
        return -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0;
    }
    return 0.0;
}

void easu_main(uint3 id) {
    if (pc.src_w == 0u || pc.src_h == 0u || pc.dst_w == 0u || pc.dst_h == 0u ||
        pc.src == 0ul || pc.dst == 0ul ||
        id.x >= pc.dst_w || id.y >= pc.dst_h) {
        return;
    }
    // Output pixel centre in source texel space.
    float2 scale = float2(float(pc.src_w) / float(pc.dst_w), float(pc.src_h) / float(pc.dst_h));
    float2 p = (float2(id.xy) + 0.5) * scale - 0.5;
    int2 b = int2(floor(p));
    float2 f = p - float2(b);

    // Fetch nearest 2x2 once; reused for luma gradient, 4x4 filter, and deringing (16 BDA loads/px).
    float4 c00 = src_at(b.x, b.y);
    float4 c10 = src_at(b.x + 1, b.y);
    float4 c01 = src_at(b.x, b.y + 1);
    float4 c11 = src_at(b.x + 1, b.y + 1);

    // Gradient of the nearest 2x2 (Sobel-like on luma).
    float l00 = luma(c00);
    float l10 = luma(c10);
    float l01 = luma(c01);
    float l11 = luma(c11);
    float2 g = float2((l10 - l00) + (l11 - l01), (l01 - l00) + (l11 - l10));
    float glen = length(g);
    // Edge direction (along the edge) and how strong the edge is.
    float2 dir = glen > 1e-5 ? float2(-g.y, g.x) / glen : float2(1.0, 0.0);
    float edge = saturate(glen * 4.0);
    // Stretch the kernel along the edge, narrow it across.
    float along = 1.0 + 0.5 * edge;
    float across = 1.0 / (1.0 + 0.5 * edge);

    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    float wsum = 0.0;
    for (int j = -1; j <= 2; j++) {
        for (int i = -1; i <= 2; i++) {
            float2 d = float2(float(i), float(j)) - f;
            float da = dot(d, dir) / along;
            float dc = dot(d, float2(-dir.y, dir.x)) / across;
            float w = cubic(da) * cubic(dc);
            float4 tap;
            if (j == 0 && i == 0) {
                tap = c00;
            } else if (j == 0 && i == 1) {
                tap = c10;
            } else if (j == 1 && i == 0) {
                tap = c01;
            } else if (j == 1 && i == 1) {
                tap = c11;
            } else {
                tap = src_at(b.x + i, b.y + j);
            }
            sum += w * tap;
            wsum += w;
        }
    }
    float4 c = sum / max(wsum, 1e-5);

    // Deringing: stay within the nearest 2x2's colours.
    float4 lo = min(min(c00, c10), min(c01, c11));
    float4 hi = max(max(c00, c10), max(c01, c11));
    c = clamp(c, lo, hi);

    uint *dst = (uint *)pc.dst;
    dst[id.y * pc.dst_w + id.x] = pack(c);
}

#ifdef UPSCALE_RCAS
groupshared uint sh_rcas[100];

void rcas_main(uint3 id, uint3 gid, uint3 gtid, uint gi) {
    // Operates at the output size: src is `dst_w` x `dst_h` here.
    if (pc.dst_w == 0u || pc.dst_h == 0u || pc.src == 0ul || pc.dst == 0ul) {
        return;
    }
    uint *s = (uint *)pc.src;
    int w = int(pc.dst_w);
    int h = int(pc.dst_h);
    int2 tile0 = int2(gid.xy * 8u) - int2(1, 1);
    for (uint t = gi; t < 100u; t += 64u) {
        int tx = clamp(tile0.x + int(t % 10u), 0, w - 1);
        int ty = clamp(tile0.y + int(t / 10u), 0, h - 1);
        sh_rcas[t] = s[uint(ty) * pc.dst_w + uint(tx)];
    }
    GroupMemoryBarrierWithGroupSync();
    if (id.x >= pc.dst_w || id.y >= pc.dst_h) {
        return;
    }
    uint row = gtid.y * 10u;
    uint col = gtid.x;
    float4 e = unpack(sh_rcas[row + 10u + col + 1u]);
    float4 n = unpack(sh_rcas[row + col + 1u]);
    float4 so = unpack(sh_rcas[row + 20u + col + 1u]);
    float4 we = unpack(sh_rcas[row + 10u + col]);
    float4 ea = unpack(sh_rcas[row + 10u + col + 2u]);

    float3 mn = min(min(min(n.rgb, so.rgb), min(we.rgb, ea.rgb)), e.rgb);
    float3 mx = max(max(max(n.rgb, so.rgb), max(we.rgb, ea.rgb)), e.rgb);
    // The largest negative lobe that keeps every channel within [mn, mx]:
    // out = (e + lobe * (n + s + w + e')) / (1 + 4 lobe), lobe <= 0.
    float3 lim_lo = mn / max(4.0 * mx, 1e-5);
    float3 lim_hi = (1.0 - mx) / max(4.0 * (1.0 - mn), 1e-5);
    float3 lim = min(lim_lo, lim_hi);
    float sharpness = isfinite(pc.sharpness) ? clamp(pc.sharpness, 0.0, 1.0) : 0.0;
    float lobe = -saturate(min(lim.r, min(lim.g, lim.b))) * (0.25 * sharpness);
    float3 cross = n.rgb + so.rgb + we.rgb + ea.rgb;
    float3 c = (e.rgb + lobe * cross) / max(1.0 + 4.0 * lobe, 1e-5);

    uint *dst = (uint *)pc.dst;
    dst[id.y * pc.dst_w + id.x] = pack(float4(clamp(c, mn, mx), e.a));
}
#endif
