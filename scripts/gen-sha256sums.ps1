<#
.SYNOPSIS
Generates SHA256SUMS.txt and COMMIT.txt for a Strata release directory.
#>
param(
    [Parameter(Mandatory)]
    [string]$Directory
)
$ErrorActionPreference = 'Stop'

$root = [IO.Path]::GetFullPath($Directory)
if (-not (Test-Path -LiteralPath $root -PathType Container)) {
    throw "Directory not found: $root"
}

$commit = (git rev-parse --short=12 HEAD 2>$null)
if ($commit) {
    $commitFile = Join-Path $root 'COMMIT.txt'
    [IO.File]::WriteAllText($commitFile, "$commit`n", [Text.UTF8Encoding]::new($false))
}

$files = Get-ChildItem -LiteralPath $root -File -Recurse |
    Where-Object { $_.Name -ine 'SHA256SUMS.txt' } |
    Sort-Object FullName

$lines = foreach ($f in $files) {
    $hash = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $rel = [IO.Path]::GetRelativePath($root, $f.FullName).Replace('\', '/')
    "$hash  $rel"
}

$manifestPath = Join-Path $root 'SHA256SUMS.txt'
[IO.File]::WriteAllLines($manifestPath, $lines, [Text.UTF8Encoding]::new($false))
Write-Host "[OK] Wrote $manifestPath ($($lines.Count) files)"
