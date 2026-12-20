// TDR-safe GPU indirect-argument sanitizer.
// Reads `count` indirect records from `src_bda` (with byte stride `src_stride`),
// validates bounds (plus optional GPU `count_bda` predication) so uninitialized
// or garbage values never cause an RX 580 TDR, and writes tightly packed
// Vulkan-compatible indirect records to `dst_bda`.
//
// `mode`:
//   0 = DispatchIndirect / native DispatchMeshIndirect (3 u32s: gx, gy, gz; dst stride 12)
//   1 = DrawIndirect (4 u32s: vertexCount, instanceCount, firstVertex, firstInstance; dst stride 16)
//   2 = DrawIndexedIndirect (5 u32s: indexCount, instanceCount, firstIndex, vertexOffset, firstInstance; dst stride 20)
//   3 = Emulated DispatchMeshIndirect (writes 12B DispatchIndirect at +0 and 20B DrawIndexedIndirect at +16; dst stride 36;
//       param0 = max_groups_cap, param1 = max_primitives * 3)

struct ClampIndirectPush {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint64_t count_bda;
    uint src_stride;
    uint count;
    uint mode;
    uint param0;
    uint param1;
    // Work all the records of one submission may run (MiniXS indirect.rs
    // BUDGET: threads, a dispatch group counted as 64, a mesh group as 128,
    // a draw as vertices x instances); 0 = no budget.
    uint budget_limit;
    // A u32 the clamps of one submission share (zeroed before the first).
    uint64_t budget_bda;
};

// Charges `cost` to the submission's budget. A record that does not fit
// whole runs empty (MiniXS: thousands of records each under the per-record
// bounds still ran for seconds and the host reset the GPU).
bool charge(uint cost) {
    if (cost == 0u || pc.budget_bda == 0ul || pc.budget_limit == 0u) {
        return true;
    }
    uint *budget = (uint *)pc.budget_bda;
    uint cur = budget[0];
    for (uint attempt = 0u; attempt < 64u; ++attempt) {
        if (cur >= pc.budget_limit || cost > pc.budget_limit - cur) {
            return false;
        }
        uint prev = 0u;
        InterlockedCompareExchange(budget[0], cur, cur + cost, prev);
        if (prev == cur) {
            return true;
        }
        cur = prev;
    }
    return false;
}

[[vk::push_constant]]
ConstantBuffer<ClampIndirectPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.count) {
        return;
    }
    bool active = true;
    if (pc.count_bda != 0) {
        uint* cnt_ptr = (uint*)pc.count_bda;
        if (idx >= cnt_ptr[0]) {
            active = false;
        }
    }
    uint* src = (uint*)(pc.src_bda + uint64_t(idx) * uint64_t(pc.src_stride));
    if (pc.mode == 0) {
        uint* dst = (uint*)(pc.dst_bda + uint64_t(idx) * 12);
        if (!active) {
            dst[0] = 0; dst[1] = 0; dst[2] = 0;
            return;
        }
        uint gx = src[0];
        uint gy = src[1];
        uint gz = src[2];
        uint64_t total = uint64_t(gx) * uint64_t(gy) * uint64_t(gz);
        bool ok = (gx > 0 && gy > 0 && gz > 0 && gx <= 65535 && gy <= 65535 && gz <= 65535 && total <= 1048576);
        ok = ok && charge(uint(total) * 64u);
        dst[0] = ok ? gx : 0;
        dst[1] = ok ? gy : 0;
        dst[2] = ok ? gz : 0;
    } else if (pc.mode == 1) {
        uint* dst = (uint*)(pc.dst_bda + uint64_t(idx) * 16);
        if (!active) {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
            return;
        }
        uint v = src[0];
        uint inst = src[1];
        uint64_t total_v = uint64_t(v) * uint64_t(inst);
        bool ok = (v > 0 && inst > 0 && v <= 8388608 && inst <= 65536 && total_v <= 67108864);
        ok = ok && charge(uint(total_v));
        dst[0] = ok ? v : 0;
        dst[1] = ok ? inst : 0;
        dst[2] = ok ? src[2] : 0;
        dst[3] = ok ? src[3] : 0;
    } else if (pc.mode == 3) {
        uint* dst = (uint*)(pc.dst_bda + uint64_t(idx) * 36);
        if (!active) {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
            dst[4] = 0; dst[5] = 0; dst[6] = 0; dst[7] = 0; dst[8] = 0;
            return;
        }
        uint gx = src[0];
        uint gy = src[1];
        uint gz = src[2];
        // A console mesh dispatch has one dimension: the hardware runs x
        // groups whatever the record's second and third dwords hold (the
        // title's tessellation cull writes (x, 0, 0, 0); DarlingLucia /
        // clancy-larp `emit/by_hash/code.rs`, CalcChunkOffsets). Matches
        // normalize_dispatch_mesh_1d.
        if (gx > 0) {
            gy = 1;
            gz = 1;
        }
        uint cap = pc.param0 > 0 ? min(pc.param0, 65535u) : 65535u;
        bool ok = (gx > 0 && gy == 1 && gz == 1 && gx <= 65535u);
        uint clamped_x = ok ? min(gx, cap) : 0;
        if (clamped_x > 0u && !charge(clamped_x * 128u)) {
            clamped_x = 0u;
        }
        dst[0] = clamped_x;
        dst[1] = clamped_x > 0 ? 1 : 0;
        dst[2] = clamped_x > 0 ? 1 : 0;
        dst[3] = 0;
        dst[4] = clamped_x * pc.param1; // indexCount
        dst[5] = clamped_x > 0 ? 1 : 0; // instanceCount
        dst[6] = 0; // firstIndex
        dst[7] = 0; // vertexOffset
        dst[8] = 0; // firstInstance
    } else {
        uint* dst = (uint*)(pc.dst_bda + uint64_t(idx) * 20);
        if (!active) {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0; dst[4] = 0;
            return;
        }
        uint v = src[0];
        uint inst = src[1];
        uint64_t total_v = uint64_t(v) * uint64_t(inst);
        bool ok = (v > 0 && inst > 0 && v <= 8388608 && inst <= 65536 && total_v <= 67108864);
        ok = ok && charge(uint(total_v));
        dst[0] = ok ? v : 0;
        dst[1] = ok ? inst : 0;
        dst[2] = ok ? src[2] : 0;
        dst[3] = ok ? src[3] : 0;
        dst[4] = ok ? src[4] : 0;
    }
}
