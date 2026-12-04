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

function ConvertTo-EnvironmentOverrides([string]$Spec) {
    $overrides = @{}
    if (-not $Spec) { return $overrides }
    foreach ($entry in $Spec.Split(';')) {
        if ($entry -notmatch '^([^=;]+)=(.*)$' -or [string]::IsNullOrWhiteSpace($matches[1])) {
            throw "Invalid environment override '$entry'; expected NAME=VALUE."
        }
        $name = $matches[1]
        if ($overrides.ContainsKey($name)) { throw "Duplicate environment override '$name'." }
        $overrides[$name] = $matches[2]
    }
    return $overrides
}

# Validate both arms before starting any benchmark or changing the environment.
$overridesA = ConvertTo-EnvironmentOverrides $EnvA
$overridesB = ConvertTo-EnvironmentOverrides $EnvB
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
    $overrides = if ($arm -eq "A") { $overridesA } else { $overridesB }
    $saved = @{}
    try {
        foreach ($name in $overrides.Keys) {
            $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $overrides[$name], 'Process')
        }
        & cargo run --release -p strata-cli -- run $ExePath --window --frame-times $csv --offline
        if ($LASTEXITCODE -ne 0) { throw "Benchmark run $runIdx failed with exit code $LASTEXITCODE" }
    } finally {
        foreach ($k in $saved.Keys) {
            [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process')
        }
    }
    if ($arm -eq "A") { $aFiles += $csv } else { $bFiles += $csv }
    $runFiles += $csv
}

python tools/ab_compare.py --runs $runFiles --min-pairs $Pairs
if ($LASTEXITCODE -ne 0) { throw "ABBA comparison failed with exit code $LASTEXITCODE" }
