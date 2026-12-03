@echo off
REM Strata Preset: Safe Mode 4 GB VRAM / 16 GB System RAM (Polaris RX 580 / Low-VRAM)
setlocal
set STRATA_VRAM_BUDGET_GIB=4
set STRATA_VRAM_MARGIN_MB=512
set STRATA_SAFE_TEXTURE_SHOW=1
set STRATA_ALIAS_TARGETS=0
set STRATA_COMMIT_VALVE=1
set STRATA_CARD_STEPS=1
set STRATA_WC_NO_BACK_MIN_KB=4
set STRATA_FILE_PHYSICAL=1

if "%~1"=="" (
  echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
  exit /b 1
)
strata-cli.exe run "%~1" --console series-s --vram-budget-gib 4 --window %2 %3 %4 %5 %6 %7 %8 %9
