// Copies the elements of a texture between two layouts of title memory. The
// table holds the byte offset of each element at the destination (x) and at
// the source (y), so either side may be tiled. Elements of 4, 8 or 16 bytes,
// one thread each.

struct CopyElementsPush {
    uint64_t dst_addr;
    uint64_t src_addr;
    uint64_t table_addr;
    uint32_t count;
    uint32_t dwords;
};

[[vk::push_constant]]
ConstantBuffer<CopyElementsPush> pc;

// One exit and no struct loads through a pointer (see scatter_upload.slang).
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x < pc.count) {
        uint2 off = *(uint2 *)(pc.table_addr + uint64_t(dtid.x) * 8ull);
        uint64_t dst = pc.dst_addr + uint64_t(off.x);
        uint64_t src = pc.src_addr + uint64_t(off.y);
        if (pc.dwords == 4u) {
            *(uint4 *)dst = *(uint4 *)src;
        } else if (pc.dwords == 2u) {
            *(uint2 *)dst = *(uint2 *)src;
        } else {
            *(uint32_t *)dst = *(uint32_t *)src;
        }
    }
}
