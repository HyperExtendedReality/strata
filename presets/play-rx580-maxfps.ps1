<#
.SYNOPSIS
    Turnkey RX 580 (8 GiB Polaris / no-ReBAR) + dual-CCX Ryzen max-FPS preset.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$TitleExe,
    [string]$Output = "1920x1080",
    [ValidateSet("performance", "low")]
    [string]$Quality = "performance",
    [double]$LodScale = 0.5,
    [int]$CardHomeMb = 1536,
    [switch]$GuardedMirrors,
    [switch]$VirtualGeometry,
    [switch]$Hud,
    [string]$FrameTimes = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$strataCli = Join-Path $scriptDir "..\target\release\strata-cli.exe"
if (-not (Test-Path $strataCli)) {
    $strataCli = "strata-cli.exe"
}

# Spread console threads across physical cores first (avoids dual-CCX packing on Ryzen 7 2700).
$env:STRATA_TITLE_AFFINITY = "spread"
$env:STRATA_QUALITY        = $Quality
$env:STRATA_LOD_SCALE      = "$LodScale"
$env:STRATA_LIGHT          = "standard"
$env:STRATA_CARD_HOME_MB   = "$CardHomeMb"
$env:STRATA_FRAMES_AHEAD   = "3"
$env:STRATA_SUBMIT_FRAMES  = "3"

if ($GuardedMirrors) {
    $env:STRATA_GUARDED_MIRRORS = "1"
}
if ($Hud) {
    $env:STRATA_HUD = "1"
}

$runArgs = @(
    "run", $TitleExe,
    "--window",
    "--borderless",
    "--console", "series-s",
    "--vram-budget-gib", "8",
    "--output", $Output,
    "--uncapped-present",
    "--no-global-illumination"
)
if ($VirtualGeometry) {
    $runArgs += "--virtual-geometry"
}
if ($FrameTimes -ne "") {
    $runArgs += @("--frame-times", $FrameTimes)
}
if ($ExtraArgs) {
    $runArgs += $ExtraArgs
}

& $strataCli @runArgs
exit $LASTEXITCODE
