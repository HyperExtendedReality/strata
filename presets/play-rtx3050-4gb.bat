@echo off
REM Strata Preset: NVIDIA RTX 3050 4 GB VRAM (Laptop / Desktop)
REM Enables Series S profile, 4 GB VRAM budget, safe texture show, and tight submission queue.
setlocal
set STRATA_VRAM_BUDGET_GIB=4
set STRATA_VRAM_MARGIN_MB=384
set STRATA_SAFE_TEXTURE_SHOW=1
set STRATA_SUBMIT_FRAMES=3
set STRATA_TABLED_BITS=1
set STRATA_ALIAS_TARGETS=0
set STRATA_DEFAULTS=1

if "%~1"=="" (
  echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
  exit /b 1
)
strata-cli.exe run "%~1" --console series-s --vram-budget-gib 4 --window %2 %3 %4 %5 %6 %7 %8 %9
