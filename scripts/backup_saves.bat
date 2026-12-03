@echo off
setlocal
REM Strata Turnkey Ops: Save Backup + SHA256SUMS.txt Manifest
set PROVIDER_DIR=%~1
if "%PROVIDER_DIR%"=="" set PROVIDER_DIR=%LOCALAPPDATA%\Strata\saves
echo [Strata] Backing up saves from "%PROVIDER_DIR%"...
strata-cli.exe save backup "%PROVIDER_DIR%"
if errorlevel 1 exit /b %errorlevel%
strata-cli.exe save write-manifest "%PROVIDER_DIR%"
if errorlevel 1 exit /b %errorlevel%
echo [OK] Save backup and SHA256SUMS.txt manifest complete.
