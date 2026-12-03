<#
.SYNOPSIS
    Interactive / scriptable Strata hardware configuration helper (Item #58).
#>
param(
    [ValidateSet("auto", "4gb-series-s", "8gb-balanced", "12gb-high", "20gb-ultra", "rdna4-fsr4")]
    [string]$Preset = "auto",
    [string]$ConfigPath = "$env:APPDATA\Strata\config.json"
)

$ErrorActionPreference = "Stop"

$gpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -First 1
$vramGib = if ($gpu -and $gpu.AdapterRAM) { [math]::Round($gpu.AdapterRAM / 1GB) } else { 8 }
$gpuName = if ($gpu) { $gpu.Name } else { "Unknown GPU" }

if ($Preset -eq "auto") {
    if ($gpuName -match "9070|9060|RDNA\s*4") {
        $Preset = "rdna4-fsr4"
    } elseif ($vramGib -ge 20) {
        $Preset = "20gb-ultra"
    } elseif ($vramGib -ge 12) {
        $Preset = "12gb-high"
    } elseif ($vramGib -ge 8) {
        $Preset = "8gb-balanced"
    } else {
        $Preset = "4gb-series-s"
    }
}

$cfg = [ordered]@{
    detectedGpu = $gpuName
    detectedVramGib = $vramGib
    preset = $Preset
    launcherOwnedSettings = $true
    updatedAt = (Get-Date).ToString("o")
}

$dir = Split-Path -Parent $ConfigPath
if ($dir -and -not (Test-Path $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
}
$cfg | ConvertTo-Json -Depth 4 | Set-Content -Path $ConfigPath -Encoding UTF8
Write-Host "[strata-config] Saved preset '$Preset' for '$gpuName' (${vramGib} GiB) -> $ConfigPath"
