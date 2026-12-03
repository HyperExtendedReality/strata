@echo off
setlocal
REM Strata One-Click Preset 4: Safe Mode (8-12 GB VRAM, conservative streaming & no ReBAR override)
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "STRATA_LAUNCHER_SETTINGS=1"
set "STRATA_FRAMEGEN=off"
set "STRATA_WC_BAR=0"
"%~dp0..\target\release\strata-cli.exe" run "%~1" --window --borderless --console series-x --vram-budget-gib 8 %2 %3 %4 %5 %6 %7 %8 %9
endlocal
