<#
.SYNOPSIS
    Warm all shader pipelines in a cache directory using strata-cli warm (Item #63).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$CacheDir,
    [int]$BudgetSecs = 1200,
    [switch]$ProgressJson,
    [switch]$RetryFailed
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$strataCli = Join-Path $scriptDir "..\target\release\strata-cli.exe"

$argsList = @("prepare", $CacheDir, "--full", "--budget-secs", "$BudgetSecs")
if ($ProgressJson) { $argsList += "--progress-json" }
if ($RetryFailed) { $argsList += "--retry-failed" }

& $strataCli @argsList
exit $LASTEXITCODE
