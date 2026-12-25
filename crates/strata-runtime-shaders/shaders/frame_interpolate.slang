struct Push {
    uint* previous;
    uint* current;
    float2* motion;
    uint* output;
    uint2 extent;
    float phase;
};

[[vk::push_constant]] ConstantBuffer<Push> pc;

float4 unpackRgba(uint pixel) {
    return float4(pixel & 255u, (pixel >> 8u) & 255u, (pixel >> 16u) & 255u, pixel >> 24u);
}

uint packRgba(float4 color) {
    uint4 b = uint4(floor(clamp(color, 0.0, 255.0) + 0.5));
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}

float4 sampleFrame(uint* frame, float2 position) {
    uint2 max_coord = max(pc.extent, uint2(1u, 1u)) - 1u;
    position = clamp(position, float2(0.0), float2(max_coord));
    uint2 lo = uint2(floor(position));
    uint2 hi = min(lo + 1u, max_coord);
    float2 f = position - float2(lo);
    uint row0 = lo.y * pc.extent.x;
    uint row1 = hi.y * pc.extent.x;
    return lerp(
        lerp(unpackRgba(frame[row0 + lo.x]), unpackRgba(frame[row0 + hi.x]), f.x),
        lerp(unpackRgba(frame[row1 + lo.x]), unpackRgba(frame[row1 + hi.x]), f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (pc.extent.x == 0u || pc.extent.y == 0u || any(id.xy >= pc.extent) ||
        uint64_t(pc.previous) == 0ul || uint64_t(pc.current) == 0ul ||
        uint64_t(pc.motion) == 0ul || uint64_t(pc.output) == 0ul) {
        return;
    }
    uint index = id.y * pc.extent.x + id.x;
    float phase = isfinite(pc.phase) ? clamp(pc.phase, 0.0, 1.0) : 0.0;
    if (phase == 0.0 || phase == 1.0) {
        pc.output[index] = phase == 0.0 ? pc.previous[index] : pc.current[index];
        return;
    }

    float2 delta = pc.motion[index];
    if (any(!isfinite(delta))) {
        // An invalid vector marks a disocclusion or an unavailable match.
        pc.output[index] = phase < 0.5 ? pc.previous[index] : pc.current[index];
        return;
    }
    float2 position = float2(id.xy);
    float4 a = sampleFrame(pc.previous, position - phase * delta);
    float4 b = sampleFrame(pc.current, position + (1.0 - phase) * delta);
    pc.output[index] = packRgba(lerp(a, b, phase));
}
