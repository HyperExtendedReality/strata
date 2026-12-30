// Batched BDA buffer-to-buffer copy & zero-pad scatter shader.
// Each workgroup processes one 32-byte descriptor:
//   +0x00: uint64_t src_bda
//   +0x08: uint64_t dst_bda
//   +0x10: uint32_t copy_dwords
//   +0x14: uint32_t total_dwords  (dwords in [copy_dwords, total_dwords) are zeroed)
//   +0x18: uint64_t _reserved
//
// Single-exit loop without struct loads for Polaris/RX 580 compatibility.

struct ScatterCopyPush {
    uint64_t desc_bda;
    uint32_t count;
    uint32_t _pad;
};

[[vk::push_constant]]
ConstantBuffer<ScatterCopyPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint32_t desc_idx = gid.x;
    if (desc_idx < pc.count && pc.desc_bda != 0ul) {
        uint64_t d = pc.desc_bda + uint64_t(desc_idx) * 32ull;
        uint64_t src_bda = *(uint64_t *)d;
        uint64_t dst_bda = *(uint64_t *)(d + 8ull);
        uint32_t copy_dwords = *(uint32_t *)(d + 16ull);
        uint32_t total_dwords = *(uint32_t *)(d + 20ull);
        if (dst_bda != 0ul) {
            for (uint32_t i = gtid.x; i < total_dwords; i += 64u) {
                uint32_t val = 0u;
                if (i < copy_dwords && src_bda != 0ul) {
                    val = *(uint32_t *)(src_bda + uint64_t(i) * 4ull);
                }
                *(uint32_t *)(dst_bda + uint64_t(i) * 4ull) = val;
            }
        }
    }
}
