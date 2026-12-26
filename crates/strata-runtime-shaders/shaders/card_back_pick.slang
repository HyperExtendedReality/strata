// Before `card_back.slang`: of the blocks named for a compare, those that need
// one. A block whose writers mark what they store (strata-gpu `store_marks`)
// needs one if its word is set, and the word is cleared; any other always.
//
// `list` and `picked` hold four addresses a block: the card's copy, its
// reference, title memory, the word (0: always). `args` are the groups of the
// compare; its second word counts what is picked.
struct CardBackPickPush {
    uint64_t list;
    uint64_t picked;
    uint64_t args;
    uint count;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<CardBackPickPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pc.count)
        return;
    uint64_t* entry = (uint64_t*)(pc.list + uint64_t(id.x) * 32ull);
    uint64_t mark = entry[3];
    if (mark != 0ull) {
        if (*(uint*)mark == 0u)
            return;
        *(uint*)mark = 0u;
    }
    uint n = __atomic_add(*(uint*)(pc.args + 4ull), 1u);
    uint64_t* to = (uint64_t*)(pc.picked + uint64_t(n) * 32ull);
    to[0] = entry[0];
    to[1] = entry[1];
    to[2] = entry[2];
    to[3] = 0ull;
}
