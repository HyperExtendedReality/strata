# Linux, Proton & Mesa/RADV Guide

## Current Status
- **Native Linux (`strata-cli run`)**: **Not yet wired for live guest execution.** Running `strata-cli run` on Linux exits with an explicit unsupported diagnostic. `crates/strata-hle/src/linux_loader.rs` provides pure/dry-run PE32+ section mapping, `DIR64` relocation, IAT binding, and static TLS template materialization helpers, and `strata-gpu` runs offscreen Vulkan smoke tests (`strata-cli smoke --require-gpu`) in Linux CI — neither constitutes end-to-end native Linux guest execution.
- **Native Linux Vulkan / Mesa RADV**: `strata-gpu/src/radv_alias.rs` (`VkMemoryAliasInfoRADV`, `sType = 1000999001`) targets patched Mesa/RADV for zero-copy CPU-GPU VA aliasing.
- **Proton / Wine**: External host runners are tracked separately in `docs/HOST_RUNNERS.md`. Set `WINEDLLOVERRIDES` to prevent Wine built-ins from shadowing Strata HLE shims.
- **`wineserver` RB-tree `view_tree` patch**: On workloads with 30k–136k mapped views, replacing `wineserver`'s linear view list with an RB-tree cuts view-scan stalls from ~1 s to ~18 ms.

## Reproducible Build & Isolated Runner
- Enter the Nix devShell (`flake.nix`) for `rustc`, `cargo`, `slangc`, `spirv-val`, and `cargo-xwin`.
- Run memory-capped, network-isolated tests via `scripts/run_linux_isolated.sh`.
