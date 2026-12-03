@echo off
setlocal
REM Strata Turnkey Ops: Crash-Resilient Out-of-Process PSO Prebuilder
set CACHE_DIR=%~1
if "%CACHE_DIR%"=="" set CACHE_DIR=%LOCALAPPDATA%\Strata\cache
echo [Strata] Warming PSO cache in "%CACHE_DIR%"...
strata-cli.exe warm "%CACHE_DIR%" --budget-secs 1200 --stall-secs 120
if errorlevel 1 exit /b %errorlevel%
echo [OK] PSO warm-up complete.
