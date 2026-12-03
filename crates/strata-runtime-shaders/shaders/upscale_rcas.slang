// Entry point for the rcas pass of upscale.slang.

#include "upscale.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    rcas_main(id);
}
