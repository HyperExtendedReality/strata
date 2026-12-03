# Upstream Attribution & Reproducibility Index

This index records local sibling references, licenses, fixtures, and observed verification status for audit items A01–A56. Full third-party license texts live in `THIRD_PARTY_NOTICES.md`.

| Audit Scope | Sibling / Upstream Reference | License / Notice | Verification Fixture | Observed Status (Windows Host) |
|---|---|---|---|---|
| A01, A25–A26 | cool_fox | GPL-3.0 / sibling notes | `strata-gpu` `queues`/`async_submit`, `parallel_lists` | Verified (unit + GPU) |
| A02, A18–A24, A31 | | GPL-3.0 / MIT (``) | `sparse_alias`, `memory_stack`, `uma`, `residency`, `readback` | Verified (unit + GPU) |
| A03–A04, A34–A36 | strata, VI-BR-PORT | GPL-3.0 / sibling notes | `upscaler`, `frame_interpolation`, `display`, `descriptors` | Spatial/HDR/FG unit+GPU verified; proprietary vendor DLLs unverified |
| A05, A33 | | GPL-3.0 / sibling notes | `rayquery`, `ray_probe`, `raytracing`, `d3d12_rt` | Standalone RayQuery + AS bookkeeping verified |
| A06–A09, A29, A47–A48 | XSEmu, AnyXboxX, foxhound, VI-BR-PORT | MIT / GPL-3.0 | `strata-shader` (99 tests), `d3d12_device`, `wave_ballots`, `dx_compute`, `shader_loops` | Verified (`spirv-val` + RTX 4070 / Radeon iGPU) |
| A10–A11 | XSEmu | MIT / GPL-3.0 | `d3d12_abi`, `d3d12_device`, `images`, `barriers` | Verified (headless ABI + GPU) |
| A12–A16, A37–A40 | cool_fox, AnyXboxX, strata, XSEmu | MIT / BSD-3 / LGPL-2.1 (`THIRD_PARTY_NOTICES.md`) | `loader`, `no_dll_planting`, `gdk_*`, `dstorage`, `opus`, `xma`, `audio`, `input`, `wgs`, `vfs` | Windows verified; native Linux guest execution unverified on Windows host |
| A27–A28, A41–A46, A49–A56 | XSEmu, strata, HotScarlett, vesper, cool_fox, klbf-lab | MIT / GPL-3.0 | `warm`, `overlay`, `perf`, `replay`, `smoke`, `scripts/test-launcher.ps1`, `cargo xtask switches` | Verified on Windows |
