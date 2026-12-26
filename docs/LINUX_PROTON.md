# Linux, Proton & Mesa/RADV Guide

## Current Status
- **Native Linux (`strata-cli run`)**: **Not yet wired for live guest execution.** Running `strata-cli run` on Linux exits with an explicit unsupported diagnostic. `crates/strata-hle/src/linux_loader.rs` provides pure/dry-run PE32+ section mapping, `DIR64` relocation, IAT binding, and static TLS template materialization helpers, and `strata-gpu` runs offscreen Vulkan smoke tests (`strata-cli smoke --require-gpu`) in Linux CI — neither constitutes end-to-end native Linux guest execution.
- **Native Linux Vulkan / Mesa RADV**: `strata-gpu/src/radv_alias.rs` (`VkMemoryAliasInfoRADV`, `sType = 1000999001`) targets patched Mesa/RADV for zero-copy CPU-GPU VA aliasing.
- **Proton / Wine**: External host runners are tracked separately in `docs/HOST_RUNNERS.md`. Set `WINEDLLOVERRIDES` to prevent Wine built-ins from shadowing Strata HLE shims.
- **`wineserver` RB-tree `view_tree` patch**: On workloads with 30k–136k mapped views, replacing `wineserver`'s linear view list with an RB-tree cuts view-scan stalls from ~1 s to ~18 ms.

## What builds and runs natively
`cargo run -p strata-cli -- probe`, `smoke`, `selftest`, `gpu-test` and the shader and file tools need no Proton: the graphics side is plain Vulkan. `run` still does.

If a build stops at missing `third_party/bcpack-rs/data/*.json`, the checkout is from before those six files were tracked. Update it; empty stand-ins let the build pass but break texture decoding.

## What native play still needs
Vulkan is the part that carries over. The title itself is a Windows program, and Strata leans on Windows to run it:

- **Calling convention**: about 1,600 functions the title calls are `extern "system"`, which is the Windows x64 convention only on Windows. They would have to be `extern "win64"`.
- **Loading**: `loader.rs` has the Windows loader map the title. `linux_loader.rs` only does a dry run.
- **Threads**: each title thread needs a Windows thread block reachable through `GS`, with static TLS slots.
- **Faults**: patched instructions, watched pages and crash reports rest on Windows exception handling; Linux needs `SIGSEGV`/`SIGILL` handlers, and C++ exceptions inside the title need an unwinder for Windows tables.
- **Memory**: placeholder reservations and views mapped twice need `mmap` and `memfd` versions, and page-write watching a faster one than comparing copies (`write_watch.rs`).
- **Windows, input and the system DLLs** the title imports directly.

Where Strata calls Windows for itself, `crates/strata-hle/src/no_windows.rs` stands in and reports failure, so everything builds. Replacing its entries one by one is the way in.

## Reproducible Build & Isolated Runner
- Enter the Nix devShell (`flake.nix`) for `rustc`, `cargo`, `slangc`, `spirv-val`, and `cargo-xwin`.
- Run memory-capped, network-isolated tests via `scripts/run_linux_isolated.sh`.
