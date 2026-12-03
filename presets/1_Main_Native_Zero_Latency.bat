@echo off
setlocal
REM Strata One-Click Preset 1: Main Native Zero-Latency (No FrameGen, Uncapped/Reflex)
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "STRATA_LAUNCHER_SETTINGS=1"
set "STRATA_FRAMEGEN=off"
set "STRATA_UPSCALER=native"
"%~dp0..\target\release\strata-cli.exe" run "%~1" --window --borderless --console series-x --uncapped-present %2 %3 %4 %5 %6 %7 %8 %9
endlocal
