# Strata Architecture

Strata is a clean-room, vendor-agnostic console compatibility layer built in Rust on top of a **No-API Vulkan 1.3+ (`ash`)** backend and a **direct RDNA2 → SPIR-V 1.6** shader compiler.

## Workspace Crates

- `strata-shader`: RDNA2 decoder, SSA IR, CFG structurizer (selections, loops, mid-body breaks), Wave64 liveness & subgroup-size-aware lowering, optimizer (bitcast cancellation, CSE, DCE, 128-bit BDA load coalescing), direct SPIR-V 1.6 (`PhysicalStorageBuffer64`) emitter, CPU BVH reference, and versioned persistent shader store.
- `strata-runtime-shaders`: Internal GPU passes written in Slang (`dirty_hash`, `detile`, `clamp_indirect`, `bvh_oracle`, `present_blit`, `mip_gen`, `tex_convert`) compiled at build time into embedded SPIR-V 1.6.
- `strata-formats`: Pure-Rust decoders for console texture layouts (`64KB_S`/`64KB_D`/`64KB_R_X`/`4KB_S`/linear), BCPack, XMA audio frames, and `SGD5` shader archives.
- `strata-gpu`: Raw `ash` Vulkan 1.3+ engine with 3-Tier Hybrid UMA (`VK_EXT_external_memory_host`, `DEVICE_LOCAL` mirrors, 64 KiB sparse tile aliasing), single global push-constant + bindless layout, async thin-list translation workers, dedicated transfer queue, background dword-diff readback relay, mip-chain texture manager, and deterministic frame capture/replay.
- `strata-hle`: Native x86-64 PE32+ & COFF `.lib` parser, Windows-loader-backed title mapper, static TLS redirection, Zen 2 VEH instruction emulation, VFS drive remapping, software audio mixer/XMA bridge, FidelityFX upscaler bridge, offline GDK/OS platform services, and `d3d12_xs.dll` COM vtables.
- `strata-cli`: CLI for GPU probing, self-tests, live GPU/UMA tests, PE32+/`.lib` inspection, shader census & batch pre-translation, pipeline warming, frame capture replay/diffing, and title execution.
- `xtask`: Repository hygiene checks (`asset-check`, `install-hook`).

## UMA tier policy (memory-type selection, budgets, pressure)

Implemented as pure, GPU-free code so every rule is unit-tested with synthetic
`VkPhysicalDeviceMemoryProperties` (`strata-gpu/src/memory.rs::fake_heaps`).

- **Types never used**: `LAZILY_ALLOCATED`, `PROTECTED`, `DEVICE_COHERENT_AMD`,
  `DEVICE_UNCACHED_AMD`, `RDMA_CAPABLE_NV` (`HeapTopology::select`).
- **Tier 0 (ReBAR direct, WC)**: `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` in a heap
  larger than the 256 MiB legacy BAR window (Arc, SAM/ReBAR). On integrated GPUs any such
  type qualifies. Budget: half of a partial BAR, a quarter (max 4 GiB) of a full-VRAM BAR.
  BAR offsets are recycled on unmap (first-fit + coalescing) and never exceed the budget.
- **Tier 1 (zero-copy host)**: `VK_EXT_external_memory_host` import; lazily materialized
  64 MiB chunks for `XMemVirtualAlloc` reservations. Chunks are claimed exclusively
  (`claim_chunks`/`complete_chunk`/`abort_chunk`), completions are generation-checked, and a
  reservation is not released while a chunk is in flight (`try_remove`).
- **Tier 2 (VRAM mirror)**: discrete GPUs prefer pure `DEVICE_LOCAL` (not host-visible) so the
  small BAR heap stays free; integrated GPUs use the largest device-local pool, except an APU
  carve-out under a quarter of the shared pool, which uses the shared coherent pool.
  Fallback to host memory is reported as `demoted`.
- **Upload**: host-visible coherent, uncached (write-combined), non-device-local first.
  **Readback**: `HOST_CACHED` first.
- **Budgets** (`HeapBudgetSnapshot::from_vk`): `VK_EXT_memory_budget` clamped to heap size;
  a missing/zero budget falls back to 90% of the heap with own-tracked usage; the BAR-window
  heap is not double counted; the Linux headroom is applied once (not again in `PressureGuard`).
- **Demotion** (`ResidencyManager::evict_under_pressure`): lowest priority, then LRU. Normal:
  only when over budget. Mild (72%): idle objects down to 90% of budget. Critical (82% or low
  commit): any object not used this frame, down to 80%.
