<p align="center">
  <img src="assets/readme/banner.svg" width="100%" alt="Strata – No-API Vulkan 1.3+ and Slang console compatibility layer: native x86-64, direct RDNA2 to SPIR-V 1.6, 64-bit BDA, 4-Tier Hybrid UMA">
</p>

<p align="center">
  <img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-7c5cff?style=for-the-badge">
  <img alt="Windows 10 / 11 x64" src="https://img.shields.io/badge/Windows-10%20%2F%2011%20x64-2f80ed?style=for-the-badge">
  <img alt="NVIDIA · AMD · Intel Arc" src="https://img.shields.io/badge/GPUs-NVIDIA%20%C2%B7%20AMD%20%C2%B7%20Intel%20Arc-00b894?style=for-the-badge">
  <img alt="Vulkan 1.3+ No-API" src="https://img.shields.io/badge/Vulkan-1.3%2B%20No--API-e0405a?style=for-the-badge">
  <img alt="Slang + SPIR-V 1.6" src="https://img.shields.io/badge/Shaders-Slang%20%2B%20SPIR--V%201.6-1fb9d8?style=for-the-badge">
  <img alt="Rust 2024" src="https://img.shields.io/badge/Rust-Edition%202024-f74c00?style=for-the-badge">
</p>

<p align="center">
  <b><a href="#legal--clean-room-notice">Legal &amp; Privacy</a></b> ·
  <b><a href="#highlights">Highlights</a></b> ·
  <b><a href="#4-tier-hybrid-uma">4-Tier UMA</a></b> ·
  <b><a href="#how-it-works">Architecture</a></b> ·
  <b><a href="#translation-progress--status-tracker">Status</a></b> ·
  <b><a href="#workspace-layout">Workspace</a></b> ·
  <b><a href="#what-works-today">Capabilities</a></b> ·
  <b><a href="#quick-start">Quick Start</a></b> ·
  <b><a href="#cli-reference--presets">CLI</a></b> ·
  <b><a href="#testing--verification">Tests</a></b> ·
  <b><a href="#documentation">Docs</a></b>
</p>

# Strata — No-API Vulkan & Slang Console Compatibility Layer

**Strata** is an experimental, clean-room, open-source compatibility layer written in **Rust** for running unpacked x86-64 console software natively on Windows PCs (with Linux/Proton support) across **NVIDIA, AMD, and Intel Arc** GPUs—in the spirit of Wine and Proton—without CPU emulation.

Instead of rebuilding legacy Direct3D 12 abstractions on top of console hardware primitives, Strata takes a vendor-agnostic **"No-API" Vulkan 1.3+ (`ash`)** approach paired with a **4-Tier Hybrid UMA** memory architecture, a **pure-Rust Direct RDNA2 → SPIR-V 1.6** shader compiler, **subgroup-size-aware Wave64 support** (SIMD8 / SIMD16 / Wave32 / Wave64), and **build-time Slang** runtime shaders.

---

## Legal & Clean-Room Notice

> [!IMPORTANT]
> **Strata is an independent, general-purpose software compatibility research project.**
>
> - **No Target Game:** Strata is **not** tailored to, affiliated with, or endorsed by any specific game, publisher, or console manufacturer. It is a general-purpose runtime and shader-translation architecture.
> - **No Game Files or Copyrighted Data:** This repository contains **source code only**. It does **not** distribute, link to, or provide any game executables, assets, archives, firmware, or copyrighted media.
> - **No Proprietary SDKs or Keys:** This repository contains **zero** proprietary console SDK headers, binaries, import libraries, or encryption keys. All OS/graphics interfaces are independently authored clean-room implementations based on public specifications (AMD RDNA2 ISA, Khronos Vulkan 1.3+ & SPIR-V 1.6, Slang, and Microsoft Win32/PE32+ documentation).
> - **Third-Party Code:** A few files come from other GPL-3.0-or-later and permissively licensed projects (RDNA2 instruction and GDK function tables, FFmpeg's WMA Pro XMA path, bcpack-rs, libopus); each is listed under [License & Provenance](#license--provenance) with its license.
> - **No DRM Circumvention:** Strata operates strictly on **user-supplied, already-unpacked** binaries that the user legally owns. It does **not** download, decrypt, unpack, or bypass DRM or package encryption (XVC / MSIXVC / etc.).
> - **Offline & Privacy-First by Design:** Use `--offline` or `STRATA_NETWORK=0` to route supported title networking imports through offline handlers. This is not process-wide network isolation; host DLLs and unsupported paths may still access the network. **Strata contains zero network telemetry or phone-home code**—all performance counters, HUD overlays, stall histograms, and crash logs are strictly local, opt-in debugging tools that automatically redact local usernames/paths (`scrub_sensitive_paths`).

---

## Highlights

<table>
  <tr>
    <td width="33%" valign="top">
      <b>No-API Vulkan 1.3+ (Raw <code>ash</code>)</b><br><br>
      No <code>wgpu</code>/<code>vulkano</code> wrappers, no <code>VkRenderPass</code>, no <code>VkFramebuffer</code>, and no vertex input layouts. Every shader shares <b>one global pipeline layout</b> (128 B push constants + persistent cached set-0 image/sampler descriptors) with <code>VK_KHR_dynamic_rendering</code> and batched command-list replay.
    </td>
    <td width="33%" valign="top">
      <b>4-Tier Hybrid Unified Memory</b><br><br>
      Bridges console UMA onto discrete and integrated PC GPUs with <b>Tier 0</b> direct ReBAR VRAM (<code>DEVICE_LOCAL | HOST_VISIBLE</code>), <b>Tier 1</b> zero-copy host BDA, <b>Tier 2</b> GDDR6 mirrors with <code>BufferOwnership</code> fast paths &amp; 64 KiB guarded blocks, and <b>Tier 3</b> 64 KiB sparse tiled aliasing.
    </td>
    <td width="33%" valign="top">
      <b>Real 64-bit GPU Pointers (BDA)</b><br><br>
      Uses <code>VK_KHR_buffer_device_address</code> (<code>PhysicalStorageBuffer64</code>) so raw memory accesses, constant tables, and BVH node fetches compile to direct pointer loads—eliminating 4 GiB raw-buffer limits and multi-window <code>switch</code> overhead.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <b>Direct RDNA2 → SPIR-V 1.6 (Pure Rust)</b><br><br>
      Zero runtime HLSL text generation, zero DXC compile stalls, and zero <code>dxil.dll</code> signing. Includes SSA optimization (bitcast cancellation, CSE, DCE, <b>128-bit/256-bit BDA load coalescing</b>), structured CFG (<code>OpSelectionMerge</code>/<code>OpPhi</code>), deferred &amp; shared PSO translation, and atomic disk caching.
    </td>
    <td width="33%" valign="top">
      <b>Multi-Vendor Wave64 Support (NVIDIA · AMD · Intel Arc)</b><br><br>
      Backward whole-live mask liveness keeps lane-local masks in registers while subgroup-size-aware ballots (<code>OpGroupNonUniformBallot</code>, <code>OpAtomicOr</code>, <code>subgroupSizeControl</code>) handle <b>Intel Arc SIMD8/16</b>, <b>NVIDIA &amp; AMD RDNA Wave32</b>, and <b>AMD native Wave64</b> seamlessly.
    </td>
    <td width="33%" valign="top">
      <b>Build-Time Slang Runtime Shaders</b><br><br>
      55 internal GPU compute and presentation modules (dirty-page hashing, multi-BPP/XOR texture detiling, BCPack unpacking, MSAA resolve, batched indirect clamping, scatter uploads, RectList expansion, BVH oracle, software global illumination, small-triangle culling, upscaling, GPU HUD, fullscreen present) written in <b>Slang</b> and compiled offline in <code>build.rs</code>.
    </td>
  </tr>
</table>

---

## 4-Tier Hybrid UMA

Console titles assume unified CPU↔GPU memory (`XMemVirtualAlloc`, fixed-address placeholders, and aliased 64 KiB pages). Strata bridges this onto both discrete and integrated PC GPUs through a **4-Tier Hybrid UMA** (`crates/strata-gpu/src/memory.rs`, `uma.rs`, `write_watch.rs`, `guard_blocks.rs`):

| Tier | Backing Kind | Vulkan Mechanism | Primary Workload & Key Optimizations |
| :---: | :--- | :--- | :--- |
| **Tier 0** | `RebarDirect` | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` persistently mapped 64-bit BDA in Resizable BAR / SAM VRAM (>256 MiB BAR on discrete GPUs such as ≥16 GiB ReBAR & Intel Arc, or integrated GPUs) | **Zero-copy CPU writes at native GDDR6 GPU read speed.** Eliminates `GetWriteWatch`, `sync_mirrors`, and 2× VRAM baseline overhead; bounded BAR budget with first-fit coalescing offset recycling. |
| **Tier 1** | `ZeroCopyHost` | `VirtualAlloc` / `mmap` → `VK_EXT_external_memory_host` → 64-bit BDA | Dynamic CPU-written buffers, streaming data, and lazily materialized 64 MiB chunks for `XMemVirtualAlloc` reservations (exclusive chunk claiming & generation-checked completion). |
| **Tier 2** | `VramMirror` | Pure `DEVICE_LOCAL` GDDR6 mirror + host shadow copy | Static meshes, BVHs, and textures on discrete GPUs. Uses **`BufferOwnership` fast paths** (`Shadowed`, `Final { generation }`, `GpuOwned`, `UploadOnly`) to skip unnecessary `GetWriteWatch` syscalls, baseline diffs, and readbacks; **zero-alloc `WatchedPages`** scratch buffers + 8 MiB `WATCH_AHEAD_GAP` query coalescing; optional **64 KiB read-only `GuardedRange` blocks** (`STRATA_GUARDED_MIRRORS`) for fixed-address XMem placeholder reservations; and 3-way dword-diff GPU→CPU readback. |
| **Tier 3** | `SparseTarget` | 64 KiB tiled `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` + `SparseTilePool` + `vkQueueBindSparse` | Aliased render targets, depth/stencil surfaces, UAVs, and multi-tile opaque mip tails. |

**Card home.** Title memory is tracked in 64 KiB blocks; blocks that shaders read and that do not change are kept in video memory at the same address (`card_home.rs`, on by default, `STRATA_CARD_HOME=0` to turn off, up to `STRATA_CARD_HOME_MB`, default 1024). Blocks that shaders write are compared and what changed is copied back to title memory (`card_back.rs`, `STRATA_CARD_HOME_WRITES=0` keeps them in title memory). Depth and colour plane copies now stay on the card (0.83 → 0.12 ms each at 1280×720 on the RX 580).

Memory-type selection filters out unsuitable heap types (`LAZILY_ALLOCATED`, `PROTECTED`, `DEVICE_COHERENT_AMD`, `DEVICE_UNCACHED_AMD`, `RDMA_CAPABLE_NV`), tracks live `VK_EXT_memory_budget` without double-counting BAR windows, and applies tiered pressure demotion (`ResidencyManager::evict_under_pressure`). See [`docs/architecture.md`](docs/architecture.md) for the full policy.

---

## How It Works

```text
  User-supplied unpacked x86-64 PE32+ executable
                       │
                       ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  strata-hle (PE32+ Mapper, Relocations, IAT, Static TLS, VEH)       │
  │  - Native x86-64 CPU execution (no CPU emulation)                   │
  │  - Zen 2 VEH (clwb, clzero, rdpru, monitorx, rdpid) + SSE4a patch   │
  │  - Clean-room thunks (xmem, d3d12_xs, xg_xs, DStorage, offline GDK) │
  │  - Virtualized title windows, XAudio2/XAPO/ALSA, HID + Linux evdev  │
  └─────────────────────────┬───────────────────────────────────────────┘
                            │ D3D12.X COM vtables (ThinCommandList)
                            ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  strata-gpu (No-API Vulkan 1.3+ via raw `ash`)                      │
  │  - 4-Tier UMA: Tier 0 ReBAR Direct · Tier 1 ExternalMemoryHost      │
  │                Tier 2 GDDR6 Mirrors (BufferOwnership + Guarded)     │
  │                Tier 3 64 KiB Sparse Tiled Aliasing                  │
  │  - Batched Replay + Persistent Set-0 Descriptor Cache (192 sets)    │
  │  - VK_KHR_dynamic_rendering + Cross-Platform Swapchain Presenter    │
  └─────────────────────────┬─────────────────────────┬─────────────────┘
                            │                         │
                            ▼                         ▼
  ┌──────────────────────────────────────┐  ┌───────────────────────────┐
  │  strata-shader (Pure Rust)           │  │  strata-runtime-shaders   │
  │  XBCH (zlib) -> FSSM -> RDNA2 Decode │  │  Build-time Slang -> SPV  │
  │  -> SSA -> Opt (128b/256b Coalesce)  │  │  - dirty_hash.slang       │
  │  -> Wave64-on-32 -> Direct SPIR-V 1.6│  │  - detile.slang           │
  │  -> Deferred/Shared PSO + Disk Cache │  │  - clamp_indirect.slang   │
  └──────────────────────────────────────┘  │  - bvh_oracle.slang       │
                                            │  - present_blit.slang     │
                                            └───────────────────────────┘
```

---

## Translation Progress & Status Tracker

<p align="center">
  <a href="docs/STATUS.md">
    <img src="assets/readme/translation-map.svg" width="100%" alt="Strata Translation Progress Map: 1,465 RDNA2 ISA opcodes and 396 GDK functions">
  </a>
</p>

- **CPU instructions: 100%.** Native x86-64 execution (zero CPU emulation), plus live VEH handling for Zen 2 instructions (`clwb`, `clzero`, `rdpru`, `rdpid`, `monitorx`/`mwaitx`) and runtime SSE2 binary patching for AMD SSE4a (`extrq`, `insertq`, `movntsd`, `movntss`).
- **GPU instructions (RDNA2 → SPIR-V 1.6): 100.0% (1,465 / 1,465 canonical encodings).** All 20 encoding families are at 100% (0 decode failures); every emitted SPIR-V 1.6 module passes `spirv-val --target-env vulkan1.3`.
- **GDK runtime (`xgameruntime`): 100.0% (396 / 396 functions).** 287 native Rust handlers (`XTaskQueue`, `XAsync`, `XGameSave`, `XUser`, `XPackage`, `XNetworking`, `XAccessibility`) + 109 cleanly offline-refused Store/broadcast APIs (0 remaining/stub); zero outbound network telemetry.
- **Build-time Slang runtime shaders: 100% (55 / 55 modules).** Includes `mesh_indirect_task` (`VK_EXT_mesh_shader` amplification shader) and `hdr_to_sdr`; all 55 are validated by `spirv-val` during `cargo build` (with `STRATA_PRECOMPILED_SPV_DIR` fallback when `slangc` is absent).
- **Retail title progress (experimental):** one retail title reaches playable 3D gameplay at about 5–6 fps on the development PC (RX 580 8 GB, Ryzen 7 2700, 32 GB RAM). The last runs (14 and 23 minutes) had no crash and were closed by hand. This is **not** a playable speed yet. Some metal and reflective surfaces are still drawn black or too dark, and performance is open.
- **Title shaders:** all 2,560 shaders of that title translate. 4,625 instruction cases were compared against expected results on the RX 580; the remaining mismatches are in last digits, denormals and unused forms.
- **Verified test suite & code hygiene:** `cargo test --workspace -- --skip translated_opcodes_validate` passes **2,100+ workspace tests** (0 failed; 0 `TODO`/`FIXME`/`unimplemented!` macros in `crates/`) alongside **744 documented `STRATA_*` switches** in [`docs/switches.md`](docs/switches.md).

<p align="center">
  <a href="docs/STATUS.md">
    <img src="assets/readme/status.svg" width="100%" alt="Strata Subsystem Status Tracker">
  </a>
</p>

Regenerate both charts and [`docs/STATUS.md`](docs/STATUS.md) with `cargo xtask status`. Linux CI runs workspace tests and an offscreen Vulkan smoke run on Mesa lavapipe; Windows GPU fixtures exercise NaN/Inf color exports, typed stores, null atomics, and multi-adapter Vulkan selection (`STRATA_GPU_ADAPTER` supports index, `vendor:device` hex, or name substring with automatic fallback).

---

## Workspace Layout

| Crate / Directory | Role |
| :--- | :--- |
| [`crates/strata-shader`](crates/strata-shader) | Pure-Rust RDNA2 decoder (1,465/1,465 encodings across 20 families), SSA IR & optimizer (`NonUniformEXT` sampler waterfall, 128b/256b BDA coalescing, CSE/DCE, Wave64→Wave32 folding), structured CFG, `DXBC`/`XBCH`/`FSSM` & pure-Rust LLVM 3.7 DXIL lowering, BVH64 / BMA / `SPV_KHR_ray_query` lifting, `RectList`/meshlet expansion, differential CPU oracle, and atomic SPIR-V 1.6 disk cache. |
| [`crates/strata-runtime-shaders`](crates/strata-runtime-shaders) | 55 internal **Slang** compute & presentation modules (`detile`, `bcpack_decode`, `msaa_resolve`, `dirty_hash`, `mirror_diff`, `scatter_upload`, `clamp_indirect`, `mesh_indirect_task`, `hdr_to_sdr`, `bvh_oracle`, `bma_mapping`, `light_cascade`, `light_beams`, `tri_select`, `upscale_easu/rcas`, `frame_interpolate`, `overlay_hud`, `present_blit_*`, etc.) compiled offline via `slangc` and validated with `spirv-val`. |
| [`crates/strata-formats`](crates/strata-formats) | Console asset decoders: `BCPack` (MDU rANS BC1–BC7 via vendored `bcpack-rs` with AVX2), 14-mode BC6H, `XMA1`/`XMA2` audio frames (FFmpeg WMA Pro XMA path), pure-Rust RFC 6716 `Opus`, console texture swizzle/layout tables (`64KB_S`/`64KB_D`/`_X` bank-XOR), and optional `SGD5` archive scanner. |
| [`crates/strata-gpu`](crates/strata-gpu) | Raw `ash` No-API Vulkan 1.3+ engine: **4-Tier Hybrid UMA** (`RebarDirect`, `ZeroCopyHost`, `VramMirror` with `BufferOwnership` fast paths & 64 KiB `GuardedRange`, `SparseTarget`), batched command-list replay (`batch.rs`), persistent set-0 descriptor cache (`desc_cache.rs`), deferred image write-back, async compute `TimelineScheduler`, native `VK_KHR_acceleration_structure` RT + BMA, Streamline DLSS / FSR 4 & 3.1 / Slang upscaling & FrameGen, VRAM ledger & OOM defense, SCAP replay/diff, and cross-platform swapchain presenter. |
| [`crates/strata-engine`](crates/strata-engine) | Byte-checked changes to one title build's own code: job-worker sleep on a futex, lock and queue spinning, pipeline-table cache, and guards for its pools, locks and scripts. Each has a switch; `STRATA_ENGINE=0` leaves all out. |
| [`crates/strata-jobs`](crates/strata-jobs) | Native code in place of the title's own worker jobs: simulation, visibility, scene preparation, animation, draw lists and sound mixing. `STRATA_JOBS=0` leaves all to the title. |
| [`crates/strata-hle`](crates/strata-hle) | Native x86-64 PE32+ loader (relocations, IAT, static TLS, clean `DLL_PROCESS_DETACH`), Zen 2 VEH + AMD SSE4a SSE2 patching, virtualized guest top-level windows (`title_window.rs`), `xmem` placeholder lifecycle & low-4 GiB VA spare, `d3d12_xs` console ABI & DXGI bridge, `kernelx` exports, 396/396 offline `xgameruntime`, `XAudio2` filters + `IXAPO` hosting + ALSA sink, `GameInput` + HID pads + Linux `evdev`, VFS overlay, DirectStorage, and Lua modding host. |
| [`crates/strata-cli`](crates/strata-cli) | CLI for GPU capability probing, smoke/self-tests, live GPU & 4-Tier UMA verification, PE32+/`.lib` diagnostics, title execution (`run` with frame-time CSV & `BM-v1` JSON), hardware `preflight`, crash-resilient PSO `warm`, shader `translate`/`census`, `save` management, and SCAP `replay`/`diff`/`bisect`/`trace`. |
| [`xtask`](xtask) | Repository maintenance & hygiene tasks (`status`, `test-fast`, `asset-check`, `switches`, `install-hook`). |
| [`launcher`](launcher) | Optional Tauri v2 desktop launcher (hardware readiness checks, SDK verification & rollback, save management, idle shader warm-up, and precompile progress UI). |

---

## What Works Today

Strata is an early-stage research prototype. Rows marked ✅ have runtime wiring and verification through unit/integration tests, `spirv-val --target-env vulkan1.3`, or live Vulkan 1.3+ hardware tests. See [`docs/STATUS.md`](docs/STATUS.md) and [`docs/architecture.md`](docs/architecture.md) for subsystem-level status and design notes.

<details>
<summary><b>Shader Compiler &amp; Slang Runtime Shaders</b></summary>

| Component | Status | Verified By / Current Scope |
| :--- | :---: | :--- |
| RDNA2 ISA decoder &amp; SPIR-V 1.6 emitter (`SOP*`, `VOP*`, `SMEM`, `FLAT`/`GLOBAL`/`SCRATCH`, `DS`, `MUBUF`/`MTBUF`, `MIMG`, `EXP`) | ✅ | **1,465 / 1,465 (100.0%)** canonical encodings across 20 families (`opcodes.rs`), 0 decode failures; all emitted modules pass `spirv-val --target-env vulkan1.3` (`strata-cli isa-coverage`) |
| SSA optimizer, structured CFG &amp; Wave64-on-Wave32 lowering | ✅ | Bitcast cancellation, CSE, DCE, 128b/256b BDA coalescing, `NonUniformEXT` sampler waterfall rewrite, `OpSelectionMerge`/`OpLoopMerge`/`OpSwitch` structurizer, `PairedLane2x` folded Wave64, and multi-vendor ballots (`0x5555555555555555`) |
| Graphics, mesh &amp; ray-tracing shader lowering | ✅ | VS/PS/GS/NGG `MeshEXT`, `EarlyFragmentTests`, `RectList` &amp; compute meshlet expansion, typed buffers (`tbuffer_*`) + NaN/Inf &amp; null-atomic guards, RGB9E5 3D, BVH64 Box32/Box16/Triangle/Instance + opt-in **BMA** shortcuts + `SPV_KHR_ray_query` lifter |
| Pure-Rust DXIL/DXBC &amp; deferred/shared PSO translation | ✅ | Built-in LLVM 3.7 bitcode disassembler (`dx_compute/bitcode.rs`, no external `dxc`) for compute/vertex/pixel/geometry/mesh/library; deferred D3D12 pipeline translation until first submission with shared translations across identical PSO states and atomic disk cache |
| Build-time Slang runtime shaders (55 modules) &amp; CPU oracle | ✅ | All 55 Slang modules validated by `spirv-val` during `cargo build` (with `STRATA_PRECOMPILED_SPV_DIR` fallback); pure-Rust RDNA2 differential interpreter oracle (`interp.rs`) |

</details>

<details>
<summary><b>No-API Vulkan 1.3+ Backend, 4-Tier UMA &amp; GPU Replay</b></summary>

| Component | Status | Verified By / Current Scope |
| :--- | :---: | :--- |
| **Tier 0** Direct ReBAR VRAM (`RebarDirect`) | ✅ | Persistently mapped `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` 64-bit BDA on >256 MiB BAR discrete GPUs &amp; iGPUs; zero `GetWriteWatch`, `sync_mirrors`, or 2× baseline overhead; coalescing BAR offset recycling |
| **Tier 1** Zero-Copy Host UMA (`ZeroCopyHost`) | ✅ | `VirtualAlloc`/`mmap` → `VK_EXT_external_memory_host` → 64-bit BDA; lazy 64 MiB chunk materialization with exclusive claiming &amp; generation-checked completion |
| **Tier 2** `DEVICE_LOCAL` GDDR6 Mirrors (`VramMirror`) | ✅ | `BufferOwnership` fast paths (`Shadowed`, `Final { generation }`, `GpuOwned`, `UploadOnly`), zero-alloc `WatchedPages` scratch buffers + 8 MiB `WATCH_AHEAD_GAP` coalescing, 64 KiB `GuardedRange` blocks (`STRATA_GUARDED_MIRRORS`), and 3-way dword-diff GPU→CPU readback |
| **Tier 3** 64 KiB Sparse Tiled Aliasing (`SparseTarget`) | ✅ | `SparseTilePool` + `vkQueueBindSparse` straight-range binds, heap alias ownership, `SparseMipLayout` multi-tile opaque mip tails, metadata aspect binds, and sparse render target integration |
| Batched Replay, Persistent Descriptors &amp; Deferred Write-Back | ✅ | `batch.rs` (`STRATA_BATCH_SUBMIT`) multi-draw/dispatch command-buffer batching with explicit CPU-read/scratch-wrap sync; `desc_cache.rs` (`STRATA_PERSISTENT_SETS`, default on, 192 cached set-0 sets); `STRATA_DEFER_WRITE_BACK` deferred RT/storage write-back |
| Dynamic Rendering, Textures, Async Compute &amp; OOM Defense | ✅ | `VK_KHR_dynamic_rendering`, GFX10 textures (BC1–BC7, BC6H, `SW_64KB_D`, `_X` bank-XOR, GPU compute BCPack &amp; detile), two-queue `TimelineScheduler`, `MirrorAdmissionPolicy`, `PressureGuard` + `OomCircuitBreaker`, VRAM ledger, commit-charge valve, and `SwapchainPresenter` (`Win32`/`Xlib`/`Xcb`/`Wayland`) |

</details>

<details>
<summary><b>PE32+ Loader, Console HLE, Audio &amp; Input</b></summary>

| Component | Status | Verified By / Current Scope |
| :--- | :---: | :--- |
| PE32+ Loader, TLS, Clean Exit &amp; CPU VEH | ✅ | Windows-loader-backed PE32+ mapping (`.pdata`, relocations, IAT, static TLS, side-by-side DLLs), `Title::run_to_process_exit()` (`DLL_PROCESS_DETACH`), Zen 2 VEH (`clzero`, `rdpru`, `rdpid`, `monitorx`/`mwaitx`, `clwb`), and AMD SSE4a runtime SSE2 patching |
| Virtualized Title Windows, XMem Placeholders &amp; VFS | ✅ | Virtualized top-level guest windows (`title_window.rs`) under `--window`; XMem placeholder splitting, replacement &amp; release (`xmem_reserve.rs`), low-4 GiB VA spare (`STRATA_LOW_SPARE_MB`), `PhysicalPagePool` scatter mapping, VFS drive rewriter, copy-on-write overlay, `STRATA_MODS=1`, and DirectStorage |
| Console D3D12.X ABI, DXGI, `kernelx` &amp; Offline GDK | ✅ | `d3d12_abi/console.rs` (buffer-first struct returns, RAX 8-byte returns, indirect arg type 105 dispatch), DXGI device/adapter/output hand-out, raw fault address logging, 40 GFX10 PM4 packets (`console_list.rs`), `kernelx_compat.rs` &amp; `xmem_query.rs`, and 396/396 offline `xgameruntime` (incl. offline `XStore`) |
| Audio (`XAudio2`, `IXAPO`, XMA1/2, Opus, ALSA) &amp; Input | ✅ | `XAudio2`/`AcpHal` 48 kHz mixer, voice/send filters (state-variable &amp; one-pole), title-supplied `IXAPO`/`IXAPOParameters` hosting (`xapo.rs`), flexible multi-stream XMA1/XMA2, pure-Rust Opus, `dlopen`'d ALSA float sink (`alsa_sink.rs`), `GameInput`, DS4/DualSense/Stadia/Generic HID, and Linux `evdev` keyboards (`linux_input.rs`) |

</details>

<details>
<summary><b>Ray Tracing, Display/Upscaling &amp; Diagnostics/Tooling</b></summary>

| Component | Status | Verified By / Current Scope |
| :--- | :---: | :--- |
| Native Ray Tracing &amp; BVH4/FBT Runtime | ✅ | `VK_KHR_acceleration_structure` `AccelStructManager`, temporal **BMA** shortcut table, `RayQuery` probe, `rt_diff` parity verification, and 3 `XboxBvhBuilder` modes |
| Lighting without ray tracing hardware | ✅ | Hardware ray tracing is used when the card supports it, otherwise software global illumination: `--radiance-cascades` (default), `--beam-tracing`, `--holographic-cascades`, `--visibility-bitmask` (or `STRATA_LIGHT`). `--no-global-illumination` (or `STRATA_LIGHT=standard`) leaves it out: the mean light of the room and sky, shaped by CORTAO ambient occlusion, about 1.5 ms. Cascades cost about 2.3 ms at 1280×720 on the RX 580, mean error 7.3% against a many-ray reference over six recorded scenes. One PC blue screen happened during a `--beam-tracing` run; its cause is not known |
| Small-triangle culling (`--virtual-geometry`, off by default) | ✅ | A compute pass removes triangles that touch no pixel; the picture stays identical. It only pays for very small triangles and is not a cluster-LOD system |
| Display, Upscaling &amp; Frame Generation | ✅ | Streamline DLSS SR+FG, AMD FSR 4/3.1 FG, XeSS, and built-in Slang EASU+RCAS spatial fallback; HUD-less FrameGen plane, ultrawide letterboxing, 9-tap CAS, and decoupled `FramePacer` |
| Diagnostics, Replay, Launchers &amp; Startup Hardening | ✅ | SCAP live-parity &amp; pixel-diff `replay`/`diff`/`bisect`/`trace`, `BM-v1` benchmark metrics, bounded startup/teardown (`STRATA_EXIT_GRACE_MS`, `STRATA_RUN_TIMEOUT_MS`, `STRATA_SHUTDOWN_TIMEOUT_MS`), out-of-process PSO `warm`, `scripts/launcher.ps1`, turnkey `presets/`, and Tauri v2 desktop launcher (`launcher/`) |

</details>

---

## Quick Start

### Requirements

- **OS:** Windows 10 / 11 x64 (primary); Linux through Proton, with the tools and GPU tests also building natively (see [`docs/LINUX_PROTON.md`](docs/LINUX_PROTON.md))
- **Toolchain:** Rust (Edition 2024, MSVC target on Windows) + Visual Studio C++ Build Tools
- **SDK:** [Vulkan SDK](https://vulkan.lunarg.com/) 1.3+ (provides `slangc` for build-time Slang compilation and `spirv-val` for validation tests; `STRATA_PRECOMPILED_SPV_DIR` can supply prebuilt `.spv` files when `slangc` is unavailable)
- **GPU:** **NVIDIA**, **AMD**, or **Intel Arc** Vulkan 1.3+ GPU supporting `bufferDeviceAddress`, `descriptorIndexing`, `dynamicRendering`, `sparseResidencyImage2D`, and `VK_EXT_external_memory_host` (Resizable BAR / SAM enables Tier 0 `RebarDirect` automatically)

### Build & Run Tests

```powershell
# Run all workspace unit tests (includes slangc compilation and spirv-val validation)
cargo test --workspace

# Fast pure-Rust workspace unit tests (skips the ~68s 1,465-opcode SPIR-V validation sweep)
cargo xtask test-fast

# Require spirv-val and list reported hardware skips on Windows
.\scripts\test.ps1

# Inspect your GPU's No-API Vulkan 1.3+ capabilities & ReBAR / subgroup support
cargo run -p strata-cli -- probe

# Verify scaled presentation planes and executable replay on the selected GPU
cargo run -p strata-cli -- smoke --require-gpu

# Run live GPU tests (RDNA2 BDA, Slang shaders, Zero-Copy UMA, Dynamic Rendering, Wave64-on-32)
cargo run -p strata-cli -- gpu-test

# Run live 4-Tier Hybrid UMA test (ReBAR Direct + Zero-Copy Host + GDDR6 Mirror + vkQueueBindSparse)
cargo run -p strata-cli -- uma-test
```

---

## CLI Reference & Presets

### Hardware & Smoke Verification

```powershell
strata-cli probe                                 # Query GPU No-API Vulkan 1.3+ features, ReBAR & subgroup size
strata-cli smoke [--window] [--require-gpu] [--report FILE] [--pipeline-cache-dir DIR]
                                                 # Verify compositor planes, replay diff & pipeline cache warm-up
strata-cli selftest                              # Verify embedded Slang SPIR-V & direct RDNA2 -> SPIR-V emitter
strata-cli gpu-test                              # Run live GPU tests (BDA, Slang, UMA, Wave64-on-32, BMA, ray probe)
strata-cli uma-test                              # Run live 4-Tier Hybrid UMA + vkQueueBindSparse test
strata-cli preflight [target] [--json]           # Hardware-tier & Series S auto-profile, pagefile/commit headroom check
```

### Running & Inspecting Titles

```powershell
strata-cli run <path.exe> [--window] [--borderless] [--console series-x|series-s] [--output WxH]
  [--frame-cap FPS] [--frame-interval-ms N] [--uncapped-present] [--vram-budget-gib 4|8|12]
  [--data-root DIR] [--offline] [--report FILE] [--frame-times CSV] [--capture FILE] [--capture-frame N]
  [--pipeline-cache FILE] [--no-prewarm|--cold-pipelines] [--unimplemented trap|zero|notimpl]
  [--mount D=C:/folder]... [--search-dir DIR] [--crash-log FILE] [--virtual-geometry]
  [--radiance-cascades|--beam-tracing|--holographic-cascades|--visibility-bitmask|--no-global-illumination]
strata-cli inspect <path.exe|lib>                # Parse PE32+ headers or COFF .lib & classify imports
strata-cli bind-check <path.exe>                 # Dry-run IAT resolution against Strata HLE + Host Windows
strata-cli map-test <path.exe> [--execute]       # Map PE32+, patch IAT, init TLS (+ optional entry exec)
strata-cli verify <game-dir>                     # Read-only check of unpacked game directory & PE64 executables
strata-cli config                                # Print resolved strata.toml + STRATA_* env config
strata-cli data-path <title.exe> [--data-root DIR]
strata-cli gdk-coverage [--all]                  # Audit GDK vtable routes
```

### Shaders, Pipelines & Frame Replay

```powershell
strata-cli warm <cache-dir> [pipeline-cache-file] [--manifest FILE] [--full|--mesh-only]
  [--giants-only [--floor-mb N]] [--budget-secs N] [--stall-secs N] [--retry-failed] [--progress-json]
                                                 # Crash-resilient out-of-process PSO prebuilder
strata-cli translate <file-or-dir> [--write-baseline FILE | --check-baseline FILE] [--validate] [--require-complete] [--top N]
strata-cli shaders <file-or-dir> [store-dir]     # Batch pre-translate shaders into persistent versioned store
strata-cli dx-compute <shader.dxil|dxbc> <out.spv> [tN[:space]=SGPR|uN[:space]=SGPR]...
strata-cli isa-coverage [--all]                  # Print per-opcode RDNA2 decode and SPIR-V translation coverage
strata-cli census <file-or-dir> [--json]         # Report file counts, stages, and RDNA2 word encodings
strata-cli shader-fingerprint                    # Print deterministic strata-shader fingerprint for warm-up gating
strata-cli replay <inspect <a.scap> | diff <a> <b> | bisect <a> <b> | trace <a.scap> [out.json] | run <a.scap>>
```

### Saves, Presets & Repository Maintenance

```powershell
# Save management & PS5 -> Xbox ASAV conversion
strata-cli save <list|backup|restore|restore-preview|share|import-pending|export|import|wgs-list|wgs-import|write-manifest|verify-manifest|convert-ps5> ...

# Turnkey presets & launchers
presets\play-4gb-series-s.bat <path.exe>         # 4–6 GB VRAM / Series S preset
presets\play-8gb-balanced.bat <path.exe>         # 8 GB VRAM balanced preset
presets\play-12gb-high.bat <path.exe>            # 12+ GB VRAM high preset (borderless, uncapped)
presets/play-linux-proton.sh <path.exe>          # Linux / Proton / Mesa RADV preset
pwsh -STA -File scripts/launcher.ps1             # Windows PowerShell launcher
scripts\play.ps1 -Exe <path.exe> [-Console series-x|series-s] [-Adapter <idx|name>] [-Fsr4K quality|balanced|performance]
scripts/launch_linux.sh <path.exe>               # Linux launcher (RLIMIT_NICE, 1 GiB VRAM headroom, --offline)

# Utility & repo hygiene scripts
scripts\backup_saves.bat [provider-dir]          # Save backup + SHA256SUMS.txt manifest
scripts\collect_logs.bat [out-dir]               # Diagnostic & crash log collector
scripts\warm_shaders.bat [cache-dir]             # Out-of-process PSO prebuilder wrapper
cargo xtask status                               # Regenerate status.svg, translation-map.svg, and docs/STATUS.md
cargo xtask test-fast                            # Pure-Rust workspace unit tests
cargo xtask asset-check                          # Refuse game/console content in the repository
cargo xtask switches                             # Verify documented STRATA_* switches are referenced in Rust
```

### Key Runtime Switches

Strata exposes **744 documented `STRATA_*` switches** in [`docs/switches.md`](docs/switches.md). Common switches include:

| Category | Variable | Effect |
| :--- | :--- | :--- |
| **UMA & Replay** | `STRATA_BATCH_SUBMIT=1` | Batch eligible draws/dispatches into fewer `vkQueueSubmit`s with explicit sync |
| | `STRATA_PERSISTENT_SETS=0` | Disable persistent set-0 descriptor caching (enabled by default; up to 192 sets) |
| | `STRATA_DEFER_WRITE_BACK=1` | Defer RT/storage-image copies to title memory until aliasing or host-visible boundaries |
| | `STRATA_GUARDED_MIRRORS=1` | Back committed XMem reservation chunks with Tier 2 VRAM mirrors tracked via 64 KiB read-only blocks |
| | `STRATA_CARD_HOME=0` / `STRATA_CARD_HOME_MB=<mb>` | Keep title memory that shaders read in main memory / cap the video memory used for it (on by default, 1024 MiB) |
| | `STRATA_LOW_SPARE_MB=<mb>` | Reserve low-4 GiB VA spare for 32-bit XMem placeholders |
| | `STRATA_VRAM_BUDGET_GIB=4\|8\|12` | Cap residency policy and sampled-texture budget |
| | `STRATA_VERIFY_MIRROR_DIFF=1` | Compare unreported CPU byte ranges for mirrored allocations (local diagnostics) |
| **Display & Upscaling** | `STRATA_UPSCALER=<fsr4\|fsr31\|dlss\|xess\|slang>` | Select upscaler backend (Streamline DLSS, AMD FSR 4/3.1, XeSS, or Slang EASU+RCAS) |
| | `STRATA_UNCAPPED_PRESENT=1` | Disable optional frame pacing and request immediate/mailbox presentation |
| | `STRATA_FRAMES_AHEAD=<1..4>` | CPU-ahead-of-GPU frame pacing depth (default `2`) |
| | `STRATA_HUD=1` | Draw the local frame-time HUD overlay |
| **Shaders & RT** | `STRATA_EARLY_DEPTH=1` / `STRATA_GPU_BCPACK=1` / `STRATA_GPU_DETILE=1` | Force early depth/stencil; enable GPU compute BCPack decoding & texture detiling |
| | `STRATA_PRECOMPILED_SPV_DIR=<dir>` | Build-time fallback directory of prebuilt `.spv` runtime shaders when `slangc` is unavailable |
| | `STRATA_LIGHT=<method>` | Software light on cards without ray tracing hardware: `radiancecascades` (default), `beamtracing`, `holographiccascades`, `visibilitybitmask`, `standard` (no global illumination: mean light and CORTAO ambient occlusion), `reference` (slow, for comparison) |
| | `STRATA_VIRTUAL_GEOMETRY=1` | Cull small triangles in a compute pass before the draw (off by default) |
| | `STRATA_RAY_QUERY=1` / `STRATA_BVH_BMA_PRIOR=<f>` | Enable ray-traversal loop lift verdicts / BMA child-prior pruning threshold |
| **HLE, Storage & Lifecycle** | `STRATA_NETWORK=0` / `STRATA_NO_PC_GDK=1` | Route supported Winsock/WinHTTP calls offline / disable forwarding to system `xgameruntime.dll` |
| | `STRATA_RAM_WATCHDOG=0` | Turn off the memory and disk watchdog (on by default; it ends the run before Windows runs out) |
| | `STRATA_DATA_ROOT=<dir>` / `STRATA_SAVE_DIR=<dir>` | Per-title overlay, saves, temp files, and logs |
| | `STRATA_MODS=1` / `STRATA_OVERLAY_DIR=<dir>` | Enable read-only `mods/` VFS overlay / redirect package drive writes |
| | `STRATA_EXIT_GRACE_MS` / `STRATA_RUN_TIMEOUT_MS` / `STRATA_SHUTDOWN_TIMEOUT_MS` | Bound guest unwind grace (default `5000` ms), max run time, and CLI teardown timeout (default `15000` ms) |
| | `STRATA_TRACE_FAULTS=1` / `STRATA_HANG_WATCH_S=<secs>` | Local-only VEH fault logging and hang-watch thread-stack dumps |
| | `STRATA_ALLOC=<mimalloc\|system>` | Select host global allocator (`mimalloc` default or `system` fallback) |

---

## Testing & Verification

### Smoke & Hardware Verification

- **`strata-cli smoke --window --require-gpu --report <file>`** reports first visible frame, presents, frames shown, p50/p95 frame times, replay pixel differences, adapter capabilities, and skipped checks. Without `--window`, it exercises the compositor offscreen.
- **Stand-in probe title:** Run `cargo test -p strata-hle --test probe probe_title_presents_two_planes -- --ignored` on a Windows desktop with Vulkan to test the full PE loader and both title-facing `PresentX` paths.
- **Paired GPU benchmarks:** Run `pwsh -File scripts/benchmark.ps1 -Frames 240` for cold and warm offscreen Vulkan runs with adapter/driver info, frame-time percentiles, and SHA-256 report checksums (`-BaselineSummary` gates p95/p99 regressions against `-MaxRegressionPercent`).
- **Input playback:** `strata-cli run fixture.exe --keys-file keys.txt --window --report run.json` supplies deterministic keyboard input (`frame:0 W down`, `frame:15 W up`) to the guest `GameInput` interface.
- **Instruction results:** `cargo test -p strata-cli --test instruction_results -- --ignored` runs instruction forms on the GPU against expected results. It is ignored by default and needs a case list named by `STRATA_INSTRUCTION_CASES` (made outside this repository).
- **Switch documentation:** `python scripts/check_switches.py --check` verifies that every `STRATA_*` switch is documented.
- **Shader conformance reports:** `strata-cli translate fixtures --validate --report coverage.json` writes per-program translation and validation outcomes, stage, descriptor-use counts, and rejection reasons.

### Title Runs, Shader Coverage & Pipeline Warm-Up

- **`strata-cli run <title> --window --report <file> [--frame-times <csv>]`** records frame pacing (`p50`/`p95`/`p99`/`p99.9`), per-frame `PresentX` counters, shared/never-bound pipeline stats, mirrored-memory transfers, called stubs, `d3d12.unsupported_pm4_effects`, and VFS activity. See [`docs/replay.md`](docs/replay.md) for SCAP capture and replay.
- **`strata-cli warm <cache-dir>`** compiles captured compute/graphics/mesh recipes in an isolated worker process (Windows Job Object, per-pipeline stall quarantine via `--stall-secs`, `--giants-only --floor-mb N`, `--retry-failed`, `--progress-json`, and manifest ordering via `--manifest`).
- **`strata-cli translate`** requires `spirv-val` on `PATH`; use `--check-baseline` and `--require-complete` to gate shader corpus regressions.

### Differential Verification Strategy

Strata uses a **differential, hardware-in-the-loop verification strategy**:
1. **Static SPIR-V Validation:** Every SPIR-V binary emitted by `strata-shader` is validated against Khronos `spirv-val --target-env vulkan1.3`.
2. **Differential GPU Oracles:** Complex algorithms (such as watertight RDNA2 `image_bvh64_intersect_ray` box32 sorting and `64KB_S` Morton detiling) are implemented in both pure Rust CPU reference code and Slang GPU shaders, then executed live on the GPU and compared bit-for-bit.
3. **Stand-In Probe Title:** `crates/strata-hle/src/bin/strata_probe.rs` is a Rust program built with console imports that `tests/probe.rs` loads and runs through the title loader to verify HLE imports, title DLLs, TLS on threads, unwinding, module-handle hooks, VFS, and clean exit end to end.
4. **4-Tier UMA & Hardware Tests:** `gpu-test` and `uma-test` exercise Tier 0 ReBAR direct BDA, `VK_EXT_external_memory_host`, `DEVICE_LOCAL` BDA mirrors, `VK_KHR_dynamic_rendering`, `vkQueueBindSparse`, and `Wave64-on-Wave32` directly on real Vulkan 1.3+ silicon.

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [`docs/architecture.md`](docs/architecture.md) | Workspace overview and 4-Tier UMA tier selection, budgets, and pressure demotion rules |
| [`docs/STATUS.md`](docs/STATUS.md) | Auto-generated subsystem completion tracker (`cargo xtask status`) |
| [`docs/switches.md`](docs/switches.md) | Complete reference for all 744 `STRATA_*` runtime switches |
| [`docs/launcher.md`](docs/launcher.md) | PowerShell & Tauri v2 launchers, headless launch plans, support bundles, and preflight |
| [`docs/replay.md`](docs/replay.md) | Deterministic SCAP frame capture, replay, pixel-diff, and bisection |
| [`docs/LINUX_PROTON.md`](docs/LINUX_PROTON.md) | Linux / Proton / Mesa RADV setup and isolated execution |
| [`docs/TESTING_E2E.md`](docs/TESTING_E2E.md) | End-to-end testing guide and synthetic title fixtures |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Common bring-up, VRAM, driver, and crash diagnostics |
| [`docs/PS5_SAVE_IMPORT.md`](docs/PS5_SAVE_IMPORT.md) | Save management and PS5 → Xbox ASAV conversion |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Security posture, offline handlers, and local path redaction |

---

## License & Provenance

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).

Strata is an independent clean-room implementation. No code was copied from proprietary SDKs. Code taken from other open-source projects is listed below with its license. Architectural references are public specifications (Khronos Vulkan / SPIR-V, AMD RDNA2 ISA, Slang, and Microsoft PE32+/Win32 documentation).

Third-party open-source code (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

- [`third_party/bcpack-rs`](third_party/bcpack-rs) — BCPack (MDU rANS) BC1/BC3/BC4/BC5/BC7 decoder by Ahmet Dedeler, vendored under MIT OR Apache-2.0.
- `crates/strata-formats/src/wmapro.rs` and `wmapro_tables.rs` — the XMA path of FFmpeg's WMA Pro decoder, ported to Rust under LGPL-2.1-or-later.
- `crates/strata-formats/src/opus_native/` and `opus-pure` — native Opus decoding (BSD-3-Clause, ported from libopus 1.5.2).
- The BMA traversal shortcuts follow Chen, Xie and Yuan, *BMA: A Probabilistic Sampling Framework for Accelerated BVH Traversal in Real-Time Ray Tracing*, Computers 2026, 15(6), 363 (doi:10.3390/computers15060363).
