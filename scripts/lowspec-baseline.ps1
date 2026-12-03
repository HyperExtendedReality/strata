<#
.SYNOPSIS
  Captures a low-spec baseline run using 4 GB VRAM budget and frame-time logging (Item 7.13).
#>
param(
    [Parameter(Mandatory=$true)][string]$ExePath,
    [string]$OutCsv = "lowspec-baseline.csv"
)
$ErrorActionPreference = "Stop"
& "$PSScriptRoot\lowspec-audit.ps1"
$env:STRATA_RAM_WATCHDOG = "1"
$env:STRATA_FPS_ONLY = "1"
& cargo run --release -p strata-cli -- run $ExePath --window --console series-s --vram-budget-gib 4 --output 1280x720 --frame-times $OutCsv --offline
python "$PSScriptRoot\summarize-frame-log.py" $OutCsv
