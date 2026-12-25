// What shaders wrote to 64 KiB blocks of title memory living on the card goes
// back to title memory (strata-gpu `card_home`): dwords that differ from the
// block's reference, and no others, so that what the CPU wrote between them
// meanwhile stays. The reference takes them too.
//
// One group row per block (64 groups of 64 lanes, 16 bytes a lane); the list
// holds three addresses a block: the card's copy, its reference, title memory.
struct CardBackPush {
    uint64_t list;
};

[[vk::push_constant]] ConstantBuffer<CardBackPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t entry = pc.list + uint64_t(group.y) * 24ull;
    uint64_t at = uint64_t(group.x * 64u + lane) * 16ull;
    uint4* card = (uint4*)(*(uint64_t*)entry + at);
    uint4* was = (uint4*)(*(uint64_t*)(entry + 8ull) + at);
    uint4 now = *card;
    bool4 differs = now != *was;
    if (any(differs)) {
        uint* title = (uint*)(*(uint64_t*)(entry + 16ull) + at);
        if (differs.x) title[0] = now.x;
        if (differs.y) title[1] = now.y;
        if (differs.z) title[2] = now.z;
        if (differs.w) title[3] = now.w;
        *was = now;
    }
}
