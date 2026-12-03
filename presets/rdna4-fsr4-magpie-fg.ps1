<#
.SYNOPSIS
    Turnkey RDNA 4 (RX 9000) launcher preset with FSR 4.1.2 + optional Magpie XeSS FG x3 (Item #58).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$TitleExe,
    [ValidateSet("quality", "balanced", "performance", "native")]
    [string]$FsrMode = "quality",
    [switch]$EnableMagpieFg,
    [string]$MagpieExe = "$env:LOCALAPPDATA\Magpie\Magpie.exe",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$strataCli = Join-Path $scriptDir "..\target\release\strata-cli.exe"

$env:STRATA_LAUNCHER_SETTINGS = "1"
$env:STRATA_UPSCALER = "fsr4"
$env:STRATA_FSR_VERSION = "4.1.2"
$env:STRATA_FSR_MODE = $FsrMode
$env:STRATA_DEFAULTS = "1"

if ($EnableMagpieFg) {
    $env:STRATA_FRAMEGEN = "magpie-xess-fg"
    if (Test-Path $MagpieExe) {
        Write-Host "[strata] Starting Magpie XeSS FG helper: $MagpieExe"
        Start-Process -FilePath $MagpieExe -WindowStyle Minimized
    } else {
        Write-Warning "[strata] Magpie not found at '$MagpieExe'. Continuing with FSR 4.1.2 only."
    }
}

& $strataCli run $TitleExe --window --borderless --console series-x @ExtraArgs
exit $LASTEXITCODE
