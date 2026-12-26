// What shaders wrote long ago to blocks of memory only the card uses
// (strata-gpu `card_only`) goes to title memory, as the block leaves the card
// or the title writes to it. As `card_back.slang`, but the title may have
// written since: a dword that is not what the reference says is the title's
// own and newer, and stays.
struct CardBackPush {
    uint64_t list;
    uint64_t changed;
};

[[vk::push_constant]] ConstantBuffer<CardBackPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t* entry = (uint64_t*)(pc.list + uint64_t(group.y) * 32ull);
    uint64_t at = uint64_t(group.x * 64u + lane) * 64ull;
    for (uint i = 0u; i < 4u; ++i, at += 16ull) {
        uint4 value = *(uint4*)(entry[0] + at);
        uint4* was = (uint4*)(entry[1] + at);
        uint4 before = *was;
        if (all(value == before))
            continue;
        uint* title = (uint*)(entry[2] + at);
        for (uint k = 0u; k < 4u; ++k)
            if (value[k] != before[k] && title[k] == before[k])
                title[k] = value[k];
        *was = value;
    }
}
