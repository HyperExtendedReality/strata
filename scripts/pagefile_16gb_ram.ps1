<#
.SYNOPSIS
Checks Windows pagefile / commit headroom for 16 GB RAM hosts running Strata.
#>
param(
    [int]$RecommendedCommitGb = 32
)

$os = Get-CimInstance Win32_OperatingSystem
$totalRamGb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
$totalCommitGb = [math]::Round($os.TotalVirtualMemorySize / 1MB, 1)
$freeCommitGb = [math]::Round($os.FreeVirtualMemory / 1MB, 1)

Write-Host "Host RAM: ${totalRamGb} GB | Total Commit: ${totalCommitGb} GB | Free Commit: ${freeCommitGb} GB"
if ($totalRamGb -le 16.5 -and $totalCommitGb -lt $RecommendedCommitGb) {
    Write-Warning "On 16 GB RAM systems, configuring at least a 16 GB NVMe pagefile (${RecommendedCommitGb} GB total commit) prevents WDDM commit exhaustion."
    Write-Host "You can also launch Strata with STRATA_MEMORY_PROFILE=light or very-light."
} else {
    Write-Host "[OK] Commit headroom looks healthy for Strata."
}
