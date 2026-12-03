<#
.SYNOPSIS
    Manage named save profiles (list, create, switch, backup) for Strata (Item #63).
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("list", "backup", "restore", "switch")]
    [string]$Action,
    [string]$ProfileName = "default",
    [string]$SavesRoot = "$env:LOCALAPPDATA\Strata\saves",
    [string]$ProfilesRoot = "$env:LOCALAPPDATA\Strata\save-profiles"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Path $ProfilesRoot -Force | Out-Null

switch ($Action) {
    "list" {
        Get-ChildItem -Path $ProfilesRoot -Directory | ForEach-Object { $_.Name }
    }
    "backup" {
        $dest = Join-Path $ProfilesRoot $ProfileName
        New-Item -ItemType Directory -Path $dest -Force | Out-Null
        if (Test-Path $SavesRoot) {
            Copy-Item -Path "$SavesRoot\*" -Destination $dest -Recurse -Force
            Write-Host "[save-profiles] Backed up '$SavesRoot' -> '$dest'"
        } else {
            Write-Warning "[save-profiles] Saves directory '$SavesRoot' does not exist."
        }
    }
    "restore" {
        $src = Join-Path $ProfilesRoot $ProfileName
        if (-not (Test-Path $src)) {
            throw "Profile '$ProfileName' not found at '$src'"
        }
        New-Item -ItemType Directory -Path $SavesRoot -Force | Out-Null
        Copy-Item -Path "$src\*" -Destination $SavesRoot -Recurse -Force
        Write-Host "[save-profiles] Restored profile '$ProfileName' -> '$SavesRoot'"
    }
    "switch" {
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $autoBackup = Join-Path $ProfilesRoot "auto-before-$ProfileName-$stamp"
        if (Test-Path $SavesRoot) {
            New-Item -ItemType Directory -Path $autoBackup -Force | Out-Null
            Copy-Item -Path "$SavesRoot\*" -Destination $autoBackup -Recurse -Force
        }
        $src = Join-Path $ProfilesRoot $ProfileName
        if (-not (Test-Path $src)) {
            throw "Profile '$ProfileName' not found at '$src'"
        }
        New-Item -ItemType Directory -Path $SavesRoot -Force | Out-Null
        Copy-Item -Path "$src\*" -Destination $SavesRoot -Recurse -Force
        Write-Host "[save-profiles] Switched active saves to '$ProfileName' (previous backed up to '$autoBackup')"
    }
}
