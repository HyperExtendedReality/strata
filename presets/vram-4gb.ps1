<#
.SYNOPSIS
    Turnkey 4 GB VRAM / 16 GB System RAM one-click launcher preset (Item 7.12).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$TitleExe,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$strataCli = Join-Path $scriptDir "..\target\release\strata-cli.exe"
if (-not (Test-Path $strataCli)) {
    $strataCli = "strata-cli.exe"
}

$env:STRATA_MEMORY_PROFILE = "very-light"
$env:STRATA_VRAM_BUDGET_GIB = "4"
$env:STRATA_VRAM_MARGIN_MB = "512"
$env:STRATA_SAFE_TEXTURE_SHOW = "1"
$env:STRATA_ALIAS_TARGETS = "0"
$env:STRATA_COMMIT_VALVE = "1"
$env:STRATA_CARD_STEPS = "1"
$env:STRATA_WC_NO_BACK_MIN_KB = "4"
$env:STRATA_FILE_PHYSICAL = "1"

& $strataCli run $TitleExe --console series-s --vram-budget-gib 4 --window @ExtraArgs
exit $LASTEXITCODE
