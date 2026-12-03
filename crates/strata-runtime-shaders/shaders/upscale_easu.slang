// Entry point for the easu pass of upscale.slang.

#include "upscale.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    easu_main(id);
}
