# External Host Runners (Wine / Proton)

This document tracks external Wine/Proton runner setup **separately** from Strata's native Linux Vulkan path (`scripts/launch_linux.sh`).

## Preflight & Setup

1. Probe installed host runners without mutating prefixes:
   ```bash
   ./scripts/check-host-runners.sh
   # Or with an explicit Proton binary:
   ./scripts/check-host-runners.sh /path/to/proton
   ```
2. Prepare an isolated Wine/Proton prefix and Vulkan ICD environment:
   ```bash
   ./scripts/setup-host-runner.sh --prefix "$HOME/.local/share/strata-wine" --dry-run
   ```

## Compatibility Matrix

> **Evidence policy:** Entries below are recorded only after running on the listed host runner. Unexercised environments remain marked `Unverified`.

| Path | Runner / Version | Vulkan Driver | Fixture | Observed Result |
|---|---|---|---|---|
| Native Linux (GPU smoke only) | `strata-cli smoke --require-gpu` | Mesa lavapipe (CI) | Offscreen Vulkan smoke | Verified in Linux CI (`.github/workflows/ci.yml`); does **not** exercise guest PE execution |
| Native Linux (Guest PE `run`) | `strata-cli run` | N/A | Synthetic PE probe | Unsupported (`strata-cli run` exits with explicit diagnostic; `linux_loader.rs` is dry-run/unit-tested only) |
| Wine | Wine (user-installed) | Host Mesa/NVIDIA ICD | Synthetic PE probe | Unverified on this Windows host |
| Proton | Proton (user-installed) | Host Mesa/NVIDIA ICD | Synthetic PE probe | Unverified on this Windows host |
