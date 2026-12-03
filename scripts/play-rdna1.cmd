@echo off
REM One-click RDNA 1 (RX 5000 series) preset launcher for Strata (Item 7.12)
setlocal
set "STRATA_VRAM_BUDGET_GIB=8"
set "STRATA_CONSOLE=series-s"
set "STRATA_CAS=1"
set "STRATA_OVERLAY=1"
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "EXE=%~1"
shift
pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0play.ps1" "%EXE%" --console series-s --vram-budget-gib 8 %*
