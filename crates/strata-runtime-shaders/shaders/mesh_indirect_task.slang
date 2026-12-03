// VK_EXT_mesh_shader task/amplification stage for indirect mesh launch:
// Reads a 3-word indirect mesh record (x, y, z) via BDA, clamps each dimension
// to max_groups_per_dim (default 65535), converts (X, 0, 0) -> (X, 1, 1) when
// X > 0, debits the shared work budget, and dispatches the downstream mesh stage.

struct MeshIndirectPush {
    uint64_t records_addr;
    uint64_t budget_addr;
    uint32_t record_count;
    uint32_t max_groups_per_dim;
};

struct TaskPayload {
    uint32_t record_index;
    uint32_t group_x;
    uint32_t group_y;
    uint32_t group_z;
};

[[vk::push_constant]]
ConstantBuffer<MeshIndirectPush> pc;

groupshared TaskPayload g_payload;

[shader("amplification")]
[numthreads(1, 1, 1)]
void main(uint3 gid : SV_GroupID) {
    uint32_t idx = gid.x;
    uint32_t gx = 0u;
    uint32_t gy = 0u;
    uint32_t gz = 0u;

    if (idx < pc.record_count) {
        uint32_t *rec = ((uint32_t *)pc.records_addr) + idx * 3u;
        uint32_t cap = (pc.max_groups_per_dim > 0u) ? pc.max_groups_per_dim : 65535u;
        gx = min(rec[0], cap);
        gy = min(rec[1], cap);
        gz = min(rec[2], cap);
        if (gx > 0u && gy == 0u && gz == 0u) {
            gy = 1u;
            gz = 1u;
        }
        if (pc.budget_addr != 0ul) {
            uint32_t total = gx * gy * gz;
            uint32_t *budget = (uint32_t *)pc.budget_addr;
            budget[idx] = total;
        }
    }

    g_payload.record_index = idx;
    g_payload.group_x = gx;
    g_payload.group_y = gy;
    g_payload.group_z = gz;
    DispatchMesh(gx, gy, gz, g_payload);
}
