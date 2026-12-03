@echo off
setlocal
REM Strata Turnkey Ops: Collect Diagnostic & Crash Logs
set OUT_DIR=%~1
if "%OUT_DIR%"=="" set OUT_DIR=%CD%\strata-support-bundle
echo [Strata] Collecting support bundle into "%OUT_DIR%"...
pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0support-bundle.ps1" -OutputDir "%OUT_DIR%"
if errorlevel 1 exit /b %errorlevel%
echo [OK] Support bundle written to "%OUT_DIR%".
