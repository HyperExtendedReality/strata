@echo off
setlocal
REM Strata One-Click Preset 2: Main FrameGen 2x Smooth (DLSS FG 2x / FSR 3 FG auto-selected by vendor)
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "STRATA_LAUNCHER_SETTINGS=1"
set "STRATA_DEFAULTS=1"
set "STRATA_FRAMEGEN=2x"
"%~dp0..\target\release\strata-cli.exe" run "%~1" --window --borderless --console series-x %2 %3 %4 %5 %6 %7 %8 %9
endlocal
