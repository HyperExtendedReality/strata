// Where `light_field.slang` keeps its grid, for it and for what reads the light there
// (`light_trace.slang`). In bytes from the buffer's start: the grid's place (the camera's in it, and
// the view's axes in the world), what is counted in each cell, the cells, the light there (all of it,
// then its first moment along each axis; w: the same of what is closed), the cascades.
static const uint N = 32u;
static const uint CELLS_N = N * N * N;
static const float CELL = 0.5;
static const uint64_t COUNTS_AT = 256ul;
static const uint64_t CELLS_AT = COUNTS_AT + 32ul * CELLS_N;
static const uint64_t FIELD_AT = CELLS_AT + 32ul * CELLS_N;
static const uint64_t TREE_AT = FIELD_AT + 64ul * CELLS_N;

float3 to_world(uint64_t field, float3 v) {
    float4 *h = (float4 *)field;
    return h[1].xyz * v.x + h[2].xyz * v.y + h[3].xyz * v.z;
}

// A place in view space in cells from the grid's corner.
float3 in_grid(uint64_t field, float3 v) {
    return (((float4 *)field)[0].xyz + to_world(field, v)) / CELL;
}
