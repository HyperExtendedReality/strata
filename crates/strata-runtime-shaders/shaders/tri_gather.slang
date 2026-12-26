// The second half of `tri_select.slang`: puts the triangles every meshlet of a draw keeps one behind
// the other, in their order, after the list they came from, and tells the draw how many there are.
//
// One group a meshlet. No-API: addresses only.

struct TriGatherPush {
    // The expansion's words, written by the GPU (its third and fourth: the indices' address); 0: the next.
    uint64_t words_addr;
    uint64_t indices_addr;
    // The indexed draw's five words.
    uint64_t draw_addr;
    // The meshlets there are, written by the GPU; 0: `groups`.
    uint64_t groups_addr;
    uint groups;
    // A meshlet's most.
    uint vertices;
    uint triangles;
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<TriGatherPush> pc;

groupshared uint before;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t indices = pc.indices_addr;
    if (pc.words_addr != 0ul) {
        uint *words = (uint *)pc.words_addr;
        indices = uint64_t(words[2]) | uint64_t(words[3]) << 32;
    }
    uint groups = pc.groups_addr != 0ul ? ((uint *)pc.groups_addr)[0] : pc.groups;
    uint *lists = (uint *)indices;
    uint each = 3u * pc.triangles;
    if (lane == 0u) {
        before = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint counts = 2u * groups * each;
    uint some = 0u;
    for (uint g = lane; g < group.x; g += 64u) {
        some += lists[counts + g];
    }
    InterlockedAdd(before, some);
    GroupMemoryBarrierWithGroupSync();
    uint count = min(lists[counts + group.x], pc.triangles);
    uint first = group.x * pc.vertices;
    uint to = groups * each + 3u * before;
    for (uint t = lane; t < count; t += 64u) {
        uint k = lists[group.x * each + t];
        lists[to + 3u * t] = first + (k & 255u);
        lists[to + 3u * t + 1u] = first + (k >> 8 & 255u);
        lists[to + 3u * t + 2u] = first + (k >> 16 & 255u);
    }
    if (lane == 0u && group.x + 1u == groups) {
        uint *draw = (uint *)pc.draw_addr;
        draw[0] = 3u * (before + count);
        draw[1] = 1u;
        draw[2] = draw[2] + groups * each;
    }
}
