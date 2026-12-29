// Cascaded Spatial-Hash Surface Cache GI (Unity m15_Quyb4hw + SHaRC EY-tGZn-uIQ + Enshrouded FPPfbkN2W6I).
//
// Lock-free ring-buffer patch table keyed by (CascadeLevel, QuantizedPos, OctahedralNormal).
// Mode 0 = CLEAR_FRAME      : Reset per-frame active counter.
// Mode 1 = INSERT_SAMPLE    : Quantize (pos, normal) -> lock-free hash insert + RGB9E5 radiance EMA.
// Mode 2 = UPDATE_SCRAMBLED : Quarter-res white-noise scrambled patch temporal update.
// Mode 3 = RESOLVE          : O(1) surface-cache lookup with fine->coarse cascade fallback.
// Mode 4 = DEFRAG           : Temporally amortized stale-patch eviction with parent-cascade retention.

struct SurfaceCachePush {
    uint64_t table_addr;   // 0  : Patch[capacity] (32 bytes each: key_lo, key_hi, rgb9e5, meta, pos_x, pos_y, pos_z, pad)
    uint64_t input_addr;   // 8  : RGBA32F world pos (w=valid) or radiance
    uint64_t normal_addr;  // 16 : RGBA32F world normal (w=cascade_hint)
    uint64_t color_addr;   // 24 : RGBA32F incoming radiance (mode 1/2) or output (mode 3)
    uint32_t capacity;     // 32 : power-of-two patch table capacity
    uint32_t width;        // 36
    uint32_t height;       // 40
    uint32_t mode;         // 44
    uint32_t frame;        // 48
    uint32_t max_age;      // 52
    float base_cell;       // 56 : finest cascade cell size (e.g. 0.25m)
    uint32_t cascades;     // 60 : number of cascade levels (default 4)
};

[[vk::push_constant]]
ConstantBuffer<SurfaceCachePush> pc;

struct Patch {
    uint key_lo;
    uint key_hi;
    uint rgb9e5;
    uint meta; // bits 0..15 = last_frame, bits 16..23 = samples, bits 24..27 = cascade, bit 28 = parent_locked
};

uint pack_rgb9e5(float3 rgb) {
    float3 c = clamp(max(rgb, float3(0.0, 0.0, 0.0)), float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
    float top = max(c.x, max(c.y, c.z));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 512.0 && e < 31) {
        e += 1;
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(c * scale), uint3(511u, 511u, 511u));
    return m.x | (m.y << 9) | (m.z << 18) | (uint(e) << 27);
}

float3 unpack_rgb9e5(uint v) {
    float scale = exp2(float(v >> 27) - 24.0);
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}

uint2 oct_encode_bin(float3 n) {
    float l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 p = n.xy / l1;
    if (n.z < 0.0) {
        float2 s = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    uint2 q = uint2(clamp((p * 0.5 + 0.5) * 7.999, 0.0, 7.0));
    return q;
}

uint2 hash_patch(int3 cell, uint2 oct_bin, uint cascade) {
    uint h1 = uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u ^ uint(cell.z) * 83492791u;
    uint h2 = (oct_bin.x | (oct_bin.y << 3) | (cascade << 6)) * 2654435761u ^ h1;
    h1 ^= h1 >> 16;
    h2 ^= h2 >> 15;
    if (h1 == 0u && h2 == 0u) {
        h1 = 1u;
    }
    return uint2(h1, h2);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (pc.table_addr == 0ul || pc.capacity == 0u) {
        return;
    }
    Patch *table = (Patch *)pc.table_addr;
    uint mask = pc.capacity - 1u;

    if (pc.mode == 0u) {
        uint idx = dtid.y * pc.width + dtid.x;
        if (idx < pc.capacity) {
            table[idx].key_lo = 0u;
            table[idx].key_hi = 0u;
            table[idx].rgb9e5 = 0u;
            table[idx].meta = 0u;
        }
        return;
    }

    if (pc.mode == 4u) {
        // DEFRAG: temporally amortized eviction of stale patches (respecting parent_locked bit).
        uint idx = dtid.y * pc.width + dtid.x;
        if (idx >= pc.capacity) {
            return;
        }
        if (table[idx].key_lo == 0u && table[idx].key_hi == 0u) {
            return;
        }
        uint meta = table[idx].meta;
        bool parent_locked = (meta & (1u << 28)) != 0u;
        uint last_frame = meta & 0xffffu;
        uint age = (pc.frame - last_frame) & 0xffffu;
        if (!parent_locked && age > pc.max_age) {
            table[idx].key_lo = 0u;
            table[idx].key_hi = 0u;
            table[idx].rgb9e5 = 0u;
            table[idx].meta = 0u;
        }
        return;
    }

    if (dtid.x >= pc.width || dtid.y >= pc.height || pc.input_addr == 0ul || pc.normal_addr == 0ul || pc.color_addr == 0ul) {
        return;
    }
    // Mode 2 (UPDATE_SCRAMBLED): quarter-res white-noise scrambled update.
    if (pc.mode == 2u) {
        uint scramble = (dtid.x * 1664525u + dtid.y * 1013904223u + pc.frame * 374761393u) & 3u;
        if (scramble != 0u) {
            return;
        }
    }

    uint pidx = dtid.y * pc.width + dtid.x;
    float4 pos = ((float4 *)pc.input_addr)[pidx];
    if (pos.w <= 0.0) {
        if (pc.mode == 3u) {
            ((float4 *)pc.color_addr)[pidx] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }
    float4 nrm = ((float4 *)pc.normal_addr)[pidx];
    uint2 oct = oct_encode_bin(nrm.xyz);

    if (pc.mode == 1u || pc.mode == 2u) {
        uint cascade = min(uint(max(nrm.w, 0.0)), max(pc.cascades, 1u) - 1u);
        float cell_sz = pc.base_cell * exp2(float(cascade));
        int3 cell = int3(floor(pos.xyz / max(cell_sz, 1e-4)));
        uint2 key = hash_patch(cell, oct, cascade);
        float3 rad = max(((float4 *)pc.color_addr)[pidx].xyz, float3(0.0, 0.0, 0.0));
        uint slot = key.x & mask;
        for (uint probe = 0u; probe < 8u; ++probe) {
            uint s = (slot + probe) & mask;
            uint prev_lo;
            InterlockedCompareExchange(table[s].key_lo, 0u, key.x, prev_lo);
            if (prev_lo == 0u || (prev_lo == key.x && table[s].key_hi == key.y)) {
                table[s].key_hi = key.y;
                float3 old_rad = (prev_lo == 0u) ? rad : unpack_rgb9e5(table[s].rgb9e5);
                uint samples = (prev_lo == 0u) ? 1u : min(((table[s].meta >> 16) & 0xffu) + 1u, 64u);
                float alpha = 1.0 / float(samples);
                float3 blended = lerp(old_rad, rad, alpha);
                table[s].rgb9e5 = pack_rgb9e5(blended);
                uint locked = (cascade > 0u) ? (1u << 28) : 0u;
                table[s].meta = (pc.frame & 0xffffu) | (samples << 16) | (cascade << 24) | locked;
                break;
            }
        }
        return;
    }

    // Mode 3 = RESOLVE: fine -> coarse cascade lookup.
    float3 out_rad = float3(0.0, 0.0, 0.0);
    float found = 0.0;
    float inv_cell = rcp(max(pc.base_cell, 1e-4));
    for (uint c = 0u; c < max(pc.cascades, 1u); ++c) {
        int3 cell = int3(floor(pos.xyz * inv_cell));
        inv_cell *= 0.5;
        uint2 key = hash_patch(cell, oct, c);
        uint slot = key.x & mask;
        for (uint probe = 0u; probe < 8u; ++probe) {
            uint s = (slot + probe) & mask;
            if (table[s].key_lo == key.x && table[s].key_hi == key.y) {
                out_rad = unpack_rgb9e5(table[s].rgb9e5);
                found = 1.0;
                break;
            }
            if (table[s].key_lo == 0u && table[s].key_hi == 0u) {
                break;
            }
        }
        if (found > 0.0) {
            break;
        }
    }
    ((float4 *)pc.color_addr)[pidx] = float4(out_rad, found);
}
