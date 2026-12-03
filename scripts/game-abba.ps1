<#
.SYNOPSIS
  Automated in-game ABBA comparison harness (Item 7.7).
.DESCRIPTION
  Runs complete A/B/B/A blocks and invokes tools/ab_compare.py.
  Each run ends when the guest process exits; duration and warmup are not enforced.
#>
param(
    [Parameter(Mandatory=$true)][string]$ExePath,
    [string]$EnvA = "",
    [string]$EnvB = "",
    [int]$Pairs = 6,
    [string]$OutDir = "bench-abba"
)

$ErrorActionPreference = "Stop"
if ($Pairs -lt 6 -or $Pairs % 2 -ne 0) { throw "ABBA requires an even number of pairs, at least 6." }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$order = @()
for ($i = 0; $i -lt $Pairs; $i++) {
    if ($i % 2 -eq 0) { $order += @("A", "B") } else { $order += @("B", "A") }
}

$aFiles = @()
$bFiles = @()
$runFiles = @()
$runIdx = 0
foreach ($arm in $order) {
    $runIdx++
    $csv = Join-Path $OutDir ("run_{0:D2}_{1}.csv" -f $runIdx, $arm)
    if (Test-Path -LiteralPath $csv) { throw "Refusing to reuse existing run: $csv" }
    Write-Host "[ABBA] Run $runIdx/$($order.Count) Arm=$arm -> $csv"
    $envSpec = if ($arm -eq "A") { $EnvA } else { $EnvB }
    $saved = @{}
    if ($envSpec) {
        foreach ($kv in $envSpec.Split(';')) {
            if ($kv -match '^([^=]+)=(.*)$') {
                $saved[$matches[1]] = [Environment]::GetEnvironmentVariable($matches[1])
                [Environment]::SetEnvironmentVariable($matches[1], $matches[2])
            }
        }
    }
    try {
        & cargo run --release -p strata-cli -- run $ExePath --window --frame-times $csv --offline
        if ($LASTEXITCODE -ne 0) { throw "Benchmark run $runIdx failed with exit code $LASTEXITCODE" }
    } finally {
        foreach ($k in $saved.Keys) {
            [Environment]::SetEnvironmentVariable($k, $saved[$k])
        }
    }
    if ($arm -eq "A") { $aFiles += $csv } else { $bFiles += $csv }
    $runFiles += $csv
}

python tools/ab_compare.py --runs $runFiles --min-pairs $Pairs
if ($LASTEXITCODE -ne 0) { throw "ABBA comparison failed with exit code $LASTEXITCODE" }
