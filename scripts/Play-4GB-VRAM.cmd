@echo off
REM One-click 4 GB VRAM low-spec preset launcher for Strata (Item 7.12)
setlocal
set "STRATA_VRAM_BUDGET_GIB=4"
set "STRATA_CONSOLE=series-s"
set "STRATA_RAM_WATCHDOG=1"
set "STRATA_RAM_MAX_GB=14"
set "STRATA_FPS_ONLY=1"
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "EXE=%~1"
shift
pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0play.ps1" "%EXE%" --console series-s --vram-budget-gib 4 --output 1280x720 %*
