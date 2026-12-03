@echo off
setlocal
REM Strata Turnkey Preset: 12+ GB VRAM High Profile
set STRATA_MEMORY_PROFILE=high
set STRATA_BORDERLESS=1
if "%~1"=="" (
    echo Usage: %~nx0 ^<path-to-title.exe^> [extra args...]
    exit /b 1
)
set EXE=%~1
shift
strata-cli.exe preflight "%EXE%"
strata-cli.exe run "%EXE%" --borderless --console series-x --vram-budget-gib 12 --uncapped-present %*
