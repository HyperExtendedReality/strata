// Copies a rectangle of a texture's elements between two places in title
// memory, either of them tiled. In a tiled texture an element's place is a
// part of its column and a part of its row: the high parts (x) are added, the
// parts within a block (y) are xor-ed. Elements of 4, 8 or 16 bytes, one
// thread each.

struct CopyElementsPush {
    // Of the first element where the side is linear; of the texture where not.
    uint64_t dst_addr;
    uint64_t src_addr;
    // The parts from the rectangle's first column and row on; 0: linear.
    uint64_t dst_columns;
    uint64_t dst_rows;
    uint64_t src_columns;
    uint64_t src_rows;
    // Bytes from row to row of a linear side.
    uint32_t dst_pitch;
    uint32_t src_pitch;
    uint32_t extent; // width | height << 16
    uint32_t dwords;
};

[[vk::push_constant]]
ConstantBuffer<CopyElementsPush> pc;

uint64_t place(uint2 p, uint64_t columns, uint64_t rows, uint32_t pitch) {
    uint64_t off = uint64_t(p.y) * uint64_t(pitch) + uint64_t(p.x * pc.dwords * 4u);
    if (columns != 0ul) {
        uint2 a = *(uint2 *)(columns + uint64_t(p.x) * 8ull);
        uint2 b = *(uint2 *)(rows + uint64_t(p.y) * 8ull);
        off = uint64_t(a.x + b.x) + uint64_t(a.y ^ b.y);
    }
    return off;
}

// One exit and no struct loads through a pointer (see scatter_upload.slang).
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint2 p = dtid.xy;
    if (p.x < (pc.extent & 0xffffu) && p.y < (pc.extent >> 16)) {
        uint64_t dst = pc.dst_addr + place(p, pc.dst_columns, pc.dst_rows, pc.dst_pitch);
        uint64_t src = pc.src_addr + place(p, pc.src_columns, pc.src_rows, pc.src_pitch);
        if (pc.dwords == 4u) {
            *(uint4 *)dst = *(uint4 *)src;
        } else if (pc.dwords == 2u) {
            *(uint2 *)dst = *(uint2 *)src;
        } else {
            *(uint32_t *)dst = *(uint32_t *)src;
        }
    }
}
