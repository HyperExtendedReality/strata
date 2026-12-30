// Entry point for the rcas pass of upscale.slang.

#define UPSCALE_RCAS 1
#include "upscale.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    rcas_main(id, gid, gtid, gi);
}
