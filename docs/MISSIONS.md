# Hardware-Targeted A/B Missions

Strata's launcher supports **Missions** — short, hardware-targeted A/B runs that compare two runtime configurations on your exact GPU and VRAM tier.

## Built-In Missions
1. **Native vs Upscaler (FSR/DLSS)** (`ab-fsr-vs-native`, >=4 GiB VRAM): compares native rendering against hardware-selected upscaling.
2. **ReBAR Direct vs Standard Upload** (`ab-rebar-wc`, >=16 GiB VRAM): compares `STRATA_WC_BAR=0` against `STRATA_WC_BAR=1` on high-VRAM GPUs.

## Fix Shaders (Cache Reset)
If a driver update or interrupted run leaves stale pipeline artifacts, use **Fix Shaders (Reset Cache)** in the launcher or run:

```powershell
strata-cli clear-cache
```

This clears compiled shader/pipeline caches without touching saves or launcher settings.
