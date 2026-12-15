// GPU scatter upload & in-place constant/buffer fill over 64-bit BDA.
// mode == 0: scatter (dword_offset, value) pairs from entries_addr into dst_addr
// mode == 1: fill count dwords at dst_addr with fill_value

struct ScatterEntry {
    uint32_t dword_offset;
    uint32_t value;
};

struct ScatterUploadPush {
    uint64_t dst_addr;
    uint64_t entries_addr;
    uint32_t count;
    uint32_t mode;
    uint32_t fill_value;
    uint32_t _pad;
};

[[vk::push_constant]]
ConstantBuffer<ScatterUploadPush> pc;

// One exit and no struct loads: amdvlk on an RX 580 crashed compiling the
// early-return form (Slang wraps it in `switch (0) { default: }` with a
// branch to the end per `return`) together with a struct load through a
// raw pointer (2026-12-10; reduced with spirv-reduce).
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint32_t idx = dtid.x;
    bool write = false;
    uint64_t dst_target = 0ul;
    uint32_t value = 0u;
    if (idx < pc.count && pc.dst_addr != 0ul) {
        if (pc.mode == 0u) {
            uint64_t entry_addr = pc.entries_addr + uint64_t(idx) * 8ull;
            if (pc.entries_addr != 0ul && entry_addr >= pc.entries_addr) {
                uint32_t dword_offset = *(uint32_t *)entry_addr;
                value = *(uint32_t *)(entry_addr + 4ull);
                dst_target = pc.dst_addr + uint64_t(dword_offset) * 4ull;
                write = dword_offset != 0xFFFFFFFFu && dst_target >= pc.dst_addr;
            }
        } else {
            dst_target = pc.dst_addr + uint64_t(idx) * 4ull;
            value = pc.fill_value;
            write = dst_target >= pc.dst_addr;
        }
    }
    if (write) {
        *(uint32_t *)dst_target = value;
    }
}
