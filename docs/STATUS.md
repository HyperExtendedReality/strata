# Strata Implementation Status

> Generated automatically by `cargo xtask status`. All telemetry and diagnostics in Strata are **strictly local-only and opt-in** (zero outbound network connections).

![Strata Status](../assets/readme/status.svg)

- **Overall Subsystem Progress:** **100%**
- **Embedded Slang Runtime Shaders:** **29**
- **Privacy Posture:** Offline-by-default console networking, zero network telemetry, automatic username/path redaction in local crash/debug reports.

| Subsystem | Crate(s) | Progress | Status | Scope & Verified Capabilities |
| :--- | :--- | :---: | :--- | :--- |
| **Shader Compiler & RDNA2 ISA** | `strata-shader` | **100%** | Verified (1,465 / 1,465 · 100%) | Direct RDNA2 -> SPIR-V 1.6, FSSM v5/v6 linkage & EarlyFragmentTests, DispatchX USE_THREAD_DIMENSIONS, SampleId ANCILLARY, PairedLane2x/Wave64, DXIL multi-stage SSA, Meshlet/Barycentric GS fallback, CacheReceiptV2 |
| **Vulkan 1.3+ GPU & 4-Tier UMA** | `strata-gpu` | **100%** | Verified (11/11 Complete) | No-API dynamic rendering, 4-tier UMA (Tier 0 ReBAR direct BDA, BufferOwnership fast paths, 64 KiB guarded mirrors), batched replay, persistent set-0 descriptor cache, Depth/Stencil shadow UAV sync, 393K dynamic descriptors, 64-way sharded dirty journal, AsyncComputeScheduler, RetireQueue |
| **Memory, Residency & OOM Defense** | `strata-gpu` | **100%** | Verified (7/7 Complete) | MirrorAdmissionPolicy, LazyReadbackTracker VEH materialize, 64B chunked dirty diff, DynamicRtReserve + 16/4 MiB transient RT chunks, ReBAR-safe eviction & chunked let_go_idle, MemoryProfilePolicy, 8 GiB SpareVaWindow + above-40b host arena + LateCbvPromoter |
| **Ray Tracing & BVH** | `strata-gpu / hle` | **100%** | Verified (2/2 Complete) | VK_KHR_acceleration_structure manager, GPU blas_last_epoch sweep, sync compacted size, RT-off pass skip, async BVH4 quotas, late-writeback filter, SPV_KHR_ray_query lifter (SLOT_DXR_NORMALS, 64-matrix OBB, RDNA4 AnyHit guard) |
| **Display, Upscaling & Frame Gen** | `strata-gpu / hle` | **100%** | Verified (5/5 Complete) | Pre-HUD UpscalerContract (Streamline/FSR4/3.1/XeSS/Slang EASU+RCAS), FrameGenController HUD-less present + dual FPS + Bink movie gate, 2560x1440 UI pool, 9-tap CAS, SH ambient GI 64x36->160x90 + mirror ambient, decoupled FramePacer |
| **PE32+ Loader & Console HLE** | `strata-hle` | **100%** | Verified (396 / 396 GDK) | Native x86-64 PE32+ (network-share staging, pipeline-cache rename-race, hang-watchdog neutralization), SSE4a SSE2 patching, FORCE_MEMORY_BASED_ABI root sigs, XAccessibility* + offline GDK, 2048-pt FFT XDsp reverb + WASAPI fallback, DStorage cache |
| **Tooling, Saves & Local Debug** | `strata-cli` | **100%** | Verified (Local · Complete) | 512x64 SHM StatsRing + live monitor & anchor A/B, preflight hardware auto-defaults + SHA-256 audit, bus-bench, double-buffered XGameSave + rolling backups, VEH fault trace + hang-watch, clear_all_runtime_caches, 0 network telemetry |

---

Run `cargo xtask status` after changes to refresh `assets/readme/status.svg` and `docs/STATUS.md`.
