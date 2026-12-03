<#
.SYNOPSIS
    Turnkey RDNA 1 (RX 5000 series) launcher preset with portable mesh expansion and Wave32 lowering (Item 7.12).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$TitleExe,
    [ValidateSet("series-s", "series-x")]
    [string]$Console = "series-s",
    [int]$VramBudgetGiB = 8,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$strataCli = Join-Path $scriptDir "..\target\release\strata-cli.exe"
if (-not (Test-Path $strataCli)) {
    $strataCli = "strata-cli.exe"
}

$env:STRATA_DEFAULTS = "1"
$env:STRATA_MESH_EXPANSION = "1"
$env:STRATA_RDNA_WAVE32 = "1"
$env:STRATA_UPSCALER = "fsr"
$env:STRATA_VRAM_BUDGET_GIB = "$VramBudgetGiB"

& $strataCli run $TitleExe --window --borderless --console $Console --vram-budget-gib $VramBudgetGiB @ExtraArgs
exit $LASTEXITCODE
