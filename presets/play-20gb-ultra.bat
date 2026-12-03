@echo off
setlocal
REM Strata Turnkey Preset: >=20 GB VRAM Ultra Tier (RTX 3090/4090/5090, RX 7900 XTX)
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "STRATA_VRAM_TIER=20gb-ultra"
set "STRATA_LAUNCHER_SETTINGS=1"
set "STRATA_DEFAULTS=1"
set "STRATA_WC_BAR=1"
"%~dp0..\target\release\strata-cli.exe" run "%~1" --window --borderless --console series-x --vram-budget-gib 20 %2 %3 %4 %5 %6 %7 %8 %9
endlocal
