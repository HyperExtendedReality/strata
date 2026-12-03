<#
.SYNOPSIS
  Live rig telemetry watcher (RAM, CPU, process commit) for Strata sessions (Item 7.13).
#>
param(
    [string]$ProcessName = "strata-cli",
    [int]$IntervalSec = 2,
    [int]$Iterations = 30
)
for ($i = 1; $i -le $Iterations; $i++) {
    $os = Get-CimInstance Win32_OperatingSystem
    $freeGb = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    $proc = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue | Select-Object -First 1
    $wsMb = if ($proc) { [math]::Round($proc.WorkingSet64 / 1MB, 1) } else { 0 }
    Write-Host ("[{0:HH:mm:ss}] FreeRAM={1} GiB | {2} WS={3} MiB" -f (Get-Date), $freeGb, $ProcessName, $wsMb)
    if ($i -lt $Iterations) { Start-Sleep -Seconds $IntervalSec }
}
