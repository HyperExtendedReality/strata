<#
.SYNOPSIS
    Inspect pipeline warm-up progress sidecar JSON for a cache directory (Item #63).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$CacheDir
)

$ErrorActionPreference = "Stop"
$progressFile = Join-Path $CacheDir "pipelines.bin.warm.progress.json"
if (-not (Test-Path $progressFile)) {
    Write-Host "[warm-progress] No progress file found at $progressFile"
    exit 0
}

$data = Get-Content -Path $progressFile -Raw | ConvertFrom-Json
$compiled = 0; $failed = 0; $crashed = 0; $stalled = 0
foreach ($prop in $data.jobs.PSObject.Properties) {
    switch ($prop.Value) {
        "Compiled" { $compiled++ }
        "Failed"   { $failed++ }
        "Crashed"  { $crashed++ }
        "Stalled"  { $stalled++ }
    }
}
$total = $compiled + $failed + $crashed + $stalled
Write-Host "[warm-progress] Adapter: $($data.adapter)"
Write-Host "[warm-progress] Compiled: $compiled / $total (failed=$failed, crashed=$crashed, stalled=$stalled)"
