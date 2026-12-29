@echo off
setlocal
REM Strata Turnkey Preset: 8 GB VRAM Balanced Profile (Series S matches preflight.rs)
set STRATA_MEMORY_PROFILE=light
set STRATA_BORDERLESS=1
set STRATA_FRAME_CAP=60
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set EXE=%~1
shift
strata-cli.exe preflight "%EXE%"
strata-cli.exe run "%EXE%" --borderless --console series-s --vram-budget-gib 8 --frame-cap 60 %*
