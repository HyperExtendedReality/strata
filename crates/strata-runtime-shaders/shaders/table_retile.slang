// Moves texels between title memory in a console surface layout and tightly
// packed levels through a per-element offset table (one u32 byte offset of
// each element from the surface base, in tight order; built on the CPU from
// `SurfaceLayout::element_offset`, so tails and bank/pipe XOR match the CPU
// detiler). One thread per dword; elements are 4, 8 or 16 bytes.
// flags bits 0..7: dwords per element; bit 8: retile (tight -> title),
// clear: detile (title -> tight).

struct TableRetilePush {
    uint64_t tight_addr;
    uint64_t title_addr;
    uint64_t table_addr;
    uint32_t count;
    uint32_t flags;
};

[[vk::push_constant]]
ConstantBuffer<TableRetilePush> pc;

// One exit and no struct loads through a pointer (amdvlk on an RX 580:
// see scatter_upload.slang).
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint32_t dpe = pc.flags & 0xffu;
    uint32_t idx = dtid.x;
    if (dpe != 0u && idx < pc.count * dpe &&
        pc.tight_addr != 0ul && pc.title_addr != 0ul && pc.table_addr != 0ul) {
        uint32_t elem = idx / dpe;
        uint32_t word = idx - elem * dpe;
        uint32_t off = *(uint32_t *)(pc.table_addr + uint64_t(elem) * 4ull);
        uint64_t title = pc.title_addr + uint64_t(off) + uint64_t(word) * 4ull;
        uint64_t tight = pc.tight_addr + uint64_t(idx) * 4ull;
        if ((pc.flags & 0x100u) != 0u) {
            *(uint32_t *)title = *(uint32_t *)tight;
        } else {
            *(uint32_t *)tight = *(uint32_t *)title;
        }
    }
}
