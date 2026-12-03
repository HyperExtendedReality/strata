<#
.SYNOPSIS
    Configure a fixed Windows pagefile size (recommended 16-32 GB on 16 GB RAM PCs) (Item #63).
#>
param(
    [string]$Drive = "C:",
    [int]$InitialSizeMB = 16384,
    [int]$MaximumSizeMB = 32768,
    [switch]$WhatIf
)

$ErrorActionPreference = "Stop"

if ($WhatIf) {
    Write-Host "[set-pagefile] Dry-run: would set ${Drive}\pagefile.sys Initial=${InitialSizeMB}MB Max=${MaximumSizeMB}MB"
    exit 0
}

$cs = Get-CimInstance Win32_ComputerSystem
if ($cs.AutomaticManagedPagefile) {
    Set-CimInstance -InputObject $cs -Property @{ AutomaticManagedPagefile = $false }
}

$pfPath = "$Drive\pagefile.sys"
$existing = Get-CimInstance Win32_PageFileSetting | Where-Object { $_.Name -ieq $pfPath }
if ($existing) {
    Set-CimInstance -InputObject $existing -Property @{
        InitialSize = $InitialSizeMB
        MaximumSize = $MaximumSizeMB
    }
} else {
    New-CimInstance -ClassName Win32_PageFileSetting -Property @{
        Name        = $pfPath
        InitialSize = $InitialSizeMB
        MaximumSize = $MaximumSizeMB
    } | Out-Null
}
Write-Host "[set-pagefile] Configured $pfPath (${InitialSizeMB}MB - ${MaximumSizeMB}MB). Reboot to apply."
