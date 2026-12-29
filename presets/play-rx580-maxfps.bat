@echo off
setlocal
REM Strata Turnkey Preset: RX 580 8 GiB + Dual-CCX Ryzen Max-FPS Profile
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set "EXE=%~1"
shift

set "STRATA_TITLE_AFFINITY=spread"
set "STRATA_QUALITY=performance"
set "STRATA_LOD_SCALE=0.5"
set "STRATA_LIGHT=standard"
set "STRATA_CARD_HOME_MB=1536"
set "STRATA_FRAMES_AHEAD=3"
set "STRATA_SUBMIT_FRAMES=3"

set "CLI=%~dp0..\target\release\strata-cli.exe"
if not exist "%CLI%" set "CLI=strata-cli.exe"

"%CLI%" run "%EXE%" --window --borderless --console series-s --vram-budget-gib 8 --output 1920x1080 --uncapped-present --no-global-illumination %1 %2 %3 %4 %5 %6 %7 %8 %9
endlocal
