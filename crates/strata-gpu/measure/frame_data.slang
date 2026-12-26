// Follows a table to a record to constants, as a draw's program does: for
// the measurement `what_a_frames_own_data_costs_over_the_bus` (card_home.rs).
// slangc frame_data.slang -target spirv -entry main -stage compute -o out.spv
struct P { uint* from; uint* to; uint words; uint each; };
[[vk::push_constant]] ConstantBuffer<P> p;
[shader("compute")][numthreads(64,1,1)]
void main(uint3 t : SV_DispatchThreadID, uint g : SV_GroupIndex)
{
    uint at = 0, sum = 0;
    // Three steps: table, record, constants (the same for the whole wave).
    for (uint i = 0; i < 3; i++) { uint4 v = *(uint4*)(p.from + at); at = v.x; sum += v.y + v.z; }
    // Each lane its own row of a transform.
    if (p.each != 0) for (uint k = 0; k < 4; k++) { uint4 v = *(uint4*)(p.from + 512 + ((g * 16 + k * 4) & (p.words - 1))); sum += v.w; }
    if (g == 0) p.to[0] = sum;
}
