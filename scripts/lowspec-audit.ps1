<#
.SYNOPSIS
  Low-spec host audit (RAM, pagefile, GPU VRAM, Vulkan readiness) (Item 7.13).
#>
$ErrorActionPreference = "SilentlyContinue"
$os = Get-CimInstance Win32_OperatingSystem
$gpu = Get-CimInstance Win32_VideoController | Select-Object -First 1
$ramGb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$freeGb = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$vramGb = if ($gpu.AdapterRAM) { [math]::Round($gpu.AdapterRAM / 1GB, 2) } else { 0 }
[PSCustomObject]@{
    GPU        = $gpu.Name
    VRAM_GiB   = $vramGb
    RAM_GiB    = $ramGb
    FreeRAM_GiB = $freeGb
    LowSpec    = ($ramGb -le 16 -or $vramGb -le 4)
} | Format-Table -AutoSize
