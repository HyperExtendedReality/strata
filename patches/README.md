# Upstream Linux / Wine / Mesa / VKD3D Patchsets

Bundled patchsets for running Strata on Linux / Proton / SteamOS:

- `mesa.patch`: RADV sparse depth/UAV aliasing barrier & Wave64/Wave32 subgroup size compatibility.
- `vkd3d.patch`: VKD3D-Proton extended descriptor-heap bounds & early fence-signal wakeups.
- `vkd3d.dxil-spirv.patch`: `dxil-spirv` console root-signature & typed UAV format lowering.
- `wine.patch`: Wine `ntdll` `VirtualAlloc2` placeholder/UMA commit & >4 GiB PE relocation safety.

Apply each patch against its corresponding upstream checkout using `git apply <patch>`.
