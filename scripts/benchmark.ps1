#requires -Version 7.0
[CmdletBinding()]
param(
    [string]$Runner,
    [string[]]$Adapter = @(''),
    [ValidateRange(2, 1000000)]
    [int]$Frames = 240,
    [string]$BaselineSummary,
    [ValidateRange(0, 10000)]
    [double]$MaxRegressionPercent = 10,
    [string]$OutputRoot = (Join-Path $PSScriptRoot '../target/benchmarks')
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$runDirectory = Join-Path ([IO.Path]::GetFullPath($OutputRoot)) ([Guid]::NewGuid().ToString('N'))
$originalAdapter = $env:STRATA_GPU_ADAPTER
if ($Runner) {
    $Runner = (Get-Item -LiteralPath $Runner).FullName
}
$baseline = if ($BaselineSummary) {
    Get-Content -LiteralPath $BaselineSummary -Raw | ConvertFrom-Json -AsHashtable
}
$environment = [ordered]@{
    os = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    architecture = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
}
if ($baseline -and ($baseline.schema_version -ne 2 -or
        $baseline.frames_per_run -ne $Frames -or
        $baseline.environment.os -ne $environment.os -or
        $baseline.environment.architecture -ne $environment.architecture -or
        $baseline.adapters.Count -ne $Adapter.Count)) {
    throw 'Baseline schema, frame count, host OS, architecture or adapter count differs'
}

function Invoke-Smoke([string]$report, [string]$cache) {
    $options = @('smoke', '--require-gpu', '--frames', "$Frames", '--report', $report, '--pipeline-cache-dir', $cache)
    if ($Runner) {
        & $Runner @options | Out-Host
    } else {
        & cargo run --locked --quiet -p strata-cli -- @options | Out-Host
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Vulkan smoke failed. Results directory is $runDirectory"
    }
    return Get-Content -LiteralPath $report -Raw | ConvertFrom-Json -AsHashtable
}

$results = @()
$reports = @()
$regressions = @()
Push-Location -LiteralPath $repo
try {
    [void][IO.Directory]::CreateDirectory($runDirectory)
    for ($index = 0; $index -lt $Adapter.Count; $index++) {
        $selector = $Adapter[$index]
        $env:STRATA_GPU_ADAPTER = $selector
        $cache = Join-Path $runDirectory "adapter-$index-cache"
        $pair = [ordered]@{ selector = $selector }
        foreach ($temperature in @('cold', 'warm')) {
            $name = "adapter-$index-$temperature.json"
            $data = Invoke-Smoke (Join-Path $runDirectory $name) $cache
            if ($data.status -ne 'passed' -or $data.replay_different_pixels -ne 0) {
                throw "Vulkan smoke conformance failed in $name"
            }
            $pair[$temperature] = [ordered]@{
                report = $name
                adapter = $data.adapter
                driver_version_raw = $data.driver_version_raw
                driver_cache_loaded = $data.driver_cache_loaded
                first_output_ms = $data.first_output_ms
                frame_ms_p50 = $data.frame_ms_p50
                frame_ms_p95 = $data.frame_ms_p95
                frame_ms_p99 = $data.frame_ms_p99
                frame_ms_p999 = $data.frame_ms_p999
            }
            $reports += $name
        }
        if ($pair.cold.adapter -ne $pair.warm.adapter -or
            $pair.cold.driver_version_raw -ne $pair.warm.driver_version_raw) {
            throw "Cold and warm runs selected different adapters or drivers for $selector"
        }
        if ($baseline) {
            $reference = $baseline.adapters[$index]
            if ($reference.selector -ne $pair.selector -or
                $reference.cold.adapter -ne $pair.cold.adapter -or
                $reference.cold.driver_version_raw -ne $pair.cold.driver_version_raw -or
                $reference.warm.adapter -ne $pair.warm.adapter -or
                $reference.warm.driver_version_raw -ne $pair.warm.driver_version_raw) {
                throw "Baseline adapter or driver differs for adapter index $index"
            }
            foreach ($temperature in @('cold', 'warm')) {
                foreach ($metric in @('frame_ms_p95', 'frame_ms_p99')) {
                    $previous = $reference[$temperature][$metric]
                    $current = $pair[$temperature][$metric]
                    if ($null -eq $previous -or $previous -le 0 -or $null -eq $current -or $current -le 0) {
                        throw "Missing valid $temperature $metric for adapter index $index"
                    }
                    $change = (($current / $previous) - 1) * 100
                    if ($change -gt $MaxRegressionPercent) {
                        $regressions += [ordered]@{
                            adapter_index = $index
                            cache = $temperature
                            metric = $metric
                            change_percent = $change
                        }
                    }
                }
            }
        }
        $results += $pair
    }
    $summary = [ordered]@{
        schema_version = 2
        frames_per_run = $Frames
        environment = $environment
        adapters = $results
        regressions = $regressions
    }
    $summary | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $runDirectory 'summary.json')
    $reports += 'summary.json'
    $checksums = foreach ($name in $reports) {
        $hash = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $runDirectory $name)
        "$($hash.Hash.ToLowerInvariant())  $name"
    }
    $checksums | Set-Content -LiteralPath (Join-Path $runDirectory 'SHA256SUMS')
    Write-Output $runDirectory
    if ($regressions.Count) {
        throw "$($regressions.Count) frame-time regressions exceeded $MaxRegressionPercent percent. See summary.json."
    }
} finally {
    $env:STRATA_GPU_ADAPTER = $originalAdapter
    Pop-Location
}
