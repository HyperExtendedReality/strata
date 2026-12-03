<#
.SYNOPSIS
    Multi-save shader warming helper: iterates save profiles and runs a short warm pass (Item #63).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$TitleExe,
    [string]$ProfilesRoot = "$env:LOCALAPPDATA\Strata\save-profiles",
    [string]$CacheDir = "$env:LOCALAPPDATA\Strata\cache",
    [int]$BudgetSecsPerSave = 300
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$saveProfiles = Join-Path $scriptDir "save-profiles.ps1"
$warmAll = Join-Path $scriptDir "warm-all.ps1"

$profiles = Get-ChildItem -Path $ProfilesRoot -Directory -ErrorAction SilentlyContinue
if (-not $profiles) {
    Write-Warning "[warm-saves] No save profiles found in $ProfilesRoot; running single warm pass."
    & $warmAll -CacheDir $CacheDir -BudgetSecs $BudgetSecsPerSave
    exit $LASTEXITCODE
}

foreach ($p in $profiles) {
    Write-Host "[warm-saves] Switching to profile '$($p.Name)' and warming shaders..."
    & $saveProfiles -Action switch -ProfileName $p.Name -ProfilesRoot $ProfilesRoot
    & $warmAll -CacheDir $CacheDir -BudgetSecs $BudgetSecsPerSave
}
Write-Host "[warm-saves] Completed multi-save warming across $($profiles.Count) profile(s)."
