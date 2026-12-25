// TDR-safe GPU indirect-argument sanitizer.
// Reads `count` indirect records from `src_bda` (with byte stride `src_stride`),
// validates bounds (plus optional GPU `count_bda` predication) so uninitialized
// or garbage values never cause an RX 580 TDR, and writes tightly packed
// Vulkan-compatible indirect records to `dst_bda`.
//
// `mode`:
//   0 = DispatchIndirect / native DispatchMeshIndirect (3 u32s: gx, gy, gz; dst stride 12;
//       param0 = the adapter's per-axis group limit if > 0)
//   1 = DrawIndirect (4 u32s: vertexCount, instanceCount, firstVertex, firstInstance; dst stride 16)
//   2 = DrawIndexedIndirect (5 u32s: indexCount, instanceCount, firstIndex, vertexOffset, firstInstance; dst stride 20)
//   3 = Emulated DispatchMeshIndirect (writes 12B DispatchIndirect at +0 and 20B DrawIndexedIndirect at +16; dst stride 36;
//       param0 = max_groups_cap, param1 = max_primitives * 3).
//       With an arena the draw takes its room here, for the groups the record
// Really asks for, and dst stride is 72: at +40
//       the expansion's eight words (vertex, index pointer, groups in a row,
//       dump pointer, groups in a column)
//   4 = Native 1D DispatchMeshIndirect (normalizes (gx, 0, 0) -> (gx, 1, 1) when gx > 0, caps gx by param0 if > 0; dst stride 12)

struct ClampIndirectPush {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint64_t count_bda;
    uint src_stride;
    uint count;
    uint mode;
    uint param0;
    uint param1;
    // Work all the records of one submission may run; 0 = no budget.
    uint budget_limit;
    // A u32 the clamps of one submission share (zeroed before the first).
    uint64_t budget_bda;
    // Mode 3: the arena the draw's indices and vertices go in (0 = the CPU
    // reserved them), the u32s counting its 256-byte units taken and the
    // draws left out (then the draws cut to the cap, the most groups asked
    // and the draws over the budget), its bytes, and what one group and one
    // vertex take.
    uint64_t arena_bda;
    uint64_t counter_bda;
    uint arena_size;
    uint group_indices;
    uint group_vertices;
    uint vertex_stride;
};

// Charges `cost` to the submission's budget. A record that does not fit whole
// runs empty.
bool charge(uint cost) {
    if (cost == 0u || pc.budget_bda == 0ul || pc.budget_limit == 0u) {
        return true;
    }
    // One add, taken back when refused: a compare-and-swap here went round up
    // to 4096 times over the bus for each record, with many records at once.
    // Counted in 64s: a cost is then at most 2^20 and the limit 2^25, so it
    // takes over 4000 refused adds in flight at once to wrap the word.
    uint *budget = (uint *)pc.budget_bda;
    uint units = (cost + 63u) / 64u;
    uint limit = pc.budget_limit / 64u;
    if (units > limit) {
        return false;
    }
    uint before = 0u;
    InterlockedAdd(budget[0], units, before);
    if (before <= limit - units) {
        return true;
    }
    InterlockedAdd(budget[0], 0u - units);
    return false;
}

[[vk::push_constant]]
ConstantBuffer<ClampIndirectPush> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.count || pc.src_bda == 0ul || pc.dst_bda == 0ul) {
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
        uint cap = pc.param0 > 0 ? min(pc.param0, 65535u) : 65535u;
        bool ok = (gx > 0 && gy > 0 && gz > 0 && gx <= cap && gy <= cap && gz <= cap && total <= 1048576);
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
        uint* dst = (uint*)(pc.dst_bda + uint64_t(idx) * (pc.arena_bda != 0ul ? 72 : 36));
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
        // title's tessellation cull writes (x, 0, 0, 0)). Matches
        // normalize_dispatch_mesh_1d. Matches
        // strata_gpu::indirect_upload::normalize_dispatch_mesh_1d: console
        // DispatchMesh is 1D; hardware ignores gy/gz when gx > 0.
        if (gx > 0) {
            gy = 1;
            gz = 1;
        }
        uint cap = pc.param0 > 0 ? min(pc.param0, 65535u) : 65535u;
        bool ok = (gx > 0 && gy == 1 && gz == 1 && gx <= 65535u);
        uint clamped_x = ok ? min(gx, cap) : 0;
        if (pc.arena_bda != 0ul && ok && gx > cap) {
            // Told of: draws cut, and the most groups one asked for.
            uint *counter = (uint *)pc.counter_bda;
            InterlockedAdd(counter[2], 1u);
            InterlockedMax(counter[3], gx);
        }
        uint64_t idx_count = uint64_t(clamped_x) * uint64_t(pc.param1);
        if (idx_count > 0xFFFFFFFFull) {
            clamped_x = 0u;
            idx_count = 0ull;
        }
        if (clamped_x > 0u && !charge(clamped_x * 128u)) {
            if (pc.arena_bda != 0ul) {
                InterlockedAdd(((uint *)pc.counter_bda)[4], 1u);
            }
            clamped_x = 0u;
            idx_count = 0ull;
        }
        uint first_index = 0u;
        uint first_vertex = 0u;
        if (pc.arena_bda != 0ul) {
            uint index_at = 0u;
            uint vertex_at = 0u;
            if (clamped_x > 0u) {
                uint index_bytes = clamped_x * pc.group_indices;
                // Vertices start at a multiple of their stride, for the
                // draw's vertexOffset.
                uint bytes = index_bytes + clamped_x * pc.group_vertices + pc.vertex_stride;
                uint units = (bytes + 255u) >> 8;
                uint *counter = (uint *)pc.counter_bda;
                uint at = 0u;
                InterlockedAdd(counter[0], units, at);
                uint room = pc.arena_size >> 8;
                if (at > room || units > room - at) {
                    InterlockedAdd(counter[1], 1u);
                    clamped_x = 0u;
                    idx_count = 0ull;
                } else {
                    index_at = at << 8;
                    first_index = index_at >> 2;
                    first_vertex =
                        (index_at + index_bytes + pc.vertex_stride - 1u) / pc.vertex_stride;
                    vertex_at = first_vertex * pc.vertex_stride;
                }
            }
            uint64_t vertices = pc.arena_bda + uint64_t(vertex_at);
            uint64_t indices = pc.arena_bda + uint64_t(index_at);
            dst[9] = 0;
            dst[10] = uint(vertices);
            dst[11] = uint(vertices >> 32);
            dst[12] = uint(indices);
            dst[13] = uint(indices >> 32);
            dst[14] = cap;
            dst[15] = uint(pc.arena_bda);
            dst[16] = uint(pc.arena_bda >> 32);
            dst[17] = 1u;
        }
        dst[0] = clamped_x;
        dst[1] = clamped_x > 0 ? 1 : 0;
        dst[2] = clamped_x > 0 ? 1 : 0;
        dst[3] = 0;
        dst[4] = uint(idx_count); // indexCount
        dst[5] = clamped_x > 0 ? 1 : 0; // instanceCount
        dst[6] = first_index;
        dst[7] = first_vertex; // vertexOffset
        dst[8] = 0; // firstInstance
    } else if (pc.mode == 4) {
        uint* dst = (uint*)(pc.dst_bda + uint64_t(idx) * 12);
        if (!active) {
            dst[0] = 0; dst[1] = 0; dst[2] = 0;
            return;
        }
        uint gx = src[0];
        uint gy = src[1];
        uint gz = src[2];
        // Matches strata_gpu::indirect_upload::normalize_dispatch_mesh_1d:
        // console DispatchMesh is 1D; hardware ignores gy/gz when gx > 0.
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
