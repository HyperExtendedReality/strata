// What shaders wrote to 64 KiB blocks of title memory living on the card goes
// back to title memory (strata-gpu `card_home`): dwords that differ from the
// block's reference, and no others, so that what the CPU wrote between them
// meanwhile stays. The reference takes them too.
//
// One group row per block (16 groups of 64 lanes, 64 bytes a lane: most of a
// block did not change, and a wave that finds nothing is done after its
// loads, so fewer waves that load more); the list
// holds four words a block: the card's copy, its reference, title memory, one unused.
// `changed` counts the 16-byte pieces that differed (a wave adds once, and
// only where some did), for the log: most of the cost past reading the two
// copies is what goes to title memory over the bus.
struct CardBackPush {
    uint64_t list;
    uint64_t changed;
};

[[vk::push_constant]] ConstantBuffer<CardBackPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t entry = pc.list + uint64_t(group.y) * 32ull;
    uint64_t at = uint64_t(group.x * 64u + lane) * 64ull;
    uint4* card = (uint4*)(*(uint64_t*)entry + at);
    uint4* was = (uint4*)(*(uint64_t*)(entry + 8ull) + at);
    uint4 now[4] = { card[0], card[1], card[2], card[3] };
    uint4 off[4] = { now[0] ^ was[0], now[1] ^ was[1], now[2] ^ was[2], now[3] ^ was[3] };
    uint4 some = off[0] | off[1] | off[2] | off[3];
    if (!WaveActiveAnyTrue(any(some != 0u)))
        return;
    // The wave's bytes (4 KiB of 64 lanes, 2 of 32) again, a row of 16 bytes a lane at a time: a store then
    // fills whole cache lines. (Each lane storing its own 64 bytes sent every
    // line over the bus in four parts: three times as long as a plain copy.)
    uint n = 0u;
    uint lanes = WaveGetLaneCount();
    uint64_t row = uint64_t(group.x) * 4096ull + uint64_t(lane / lanes * lanes) * 64ull
        + uint64_t(lane % lanes) * 16ull;
    for (uint i = 0u; i < 4u; ++i, row += uint64_t(lanes) * 16ull) {
        uint4 value = *(uint4*)(*(uint64_t*)entry + row);
        uint4 diff = value ^ *(uint4*)(*(uint64_t*)(entry + 8ull) + row);
        uint4* title = (uint4*)(*(uint64_t*)(entry + 16ull) + row);
        bool part = any(diff != 0u) && !all(diff != 0u);
        if (all(diff != 0u)) {
            *title = value;
        } else if (WaveActiveCountBits(part) * 2u >= lanes) {
            // Rows changed in part all along, as vertices with a word that
            // stays: whole rows, with the title's own words in them. Over the
            // bus less than 16 bytes takes ten times as long as 16.
            if (part) {
                uint4 own = *title;
                *title = select(diff != 0u, value, own);
            }
        } else if (part) {
            // A few: only the words themselves, as the CPU may be writing the
            // one beside (a counter, an index of a ring) this moment.
            uint* word = (uint*)title;
            if (diff.x != 0u) word[0] = value.x;
            if (diff.y != 0u) word[1] = value.y;
            if (diff.z != 0u) word[2] = value.z;
            if (diff.w != 0u) word[3] = value.w;
        }
        if (any(diff != 0u)) {
            *(uint4*)(*(uint64_t*)(entry + 8ull) + row) = value;
            n += 1u;
        }
    }
    uint all = WaveActiveSum(n);
    if (WaveIsFirstLane())
        __atomic_add(*(uint*)pc.changed, all);
}
