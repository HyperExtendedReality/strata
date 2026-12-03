<#
.SYNOPSIS
    Gate memory-stop watchdog & memory.csv growth-slope telemetry for Strata runs.
.DESCRIPTION
    Monitors a running Strata process, records Private/WorkingSet/Virtual memory and
    host free physical memory to memory.csv with a rolling growth slope (MB/min), and
    terminates the process before private/commit bytes exhaust host RAM.
#>
[CmdletBinding()]
param(
    [string]$ProcessName = "strata-cli",
    [int]$ProcessId = 0,
    [double]$MaxPrivateMb = 12288,
    [double]$IntervalSec = 1.0,
    [string]$OutputCsv = "memory.csv",
    [double]$MaxDurationSec = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-HostFreeMb {
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        return [math]::Round(($os.FreePhysicalMemory / 1024.0), 2)
    } catch {
        return -1.0
    }
}

function Compute-SlopeMbPerMin {
    param([System.Collections.Generic.List[object]]$Samples)
    $n = $Samples.Count
    if ($n -lt 2) { return 0.0 }
    $sumX = 0.0; $sumY = 0.0; $sumXY = 0.0; $sumXX = 0.0
    foreach ($s in $Samples) {
        $x = $s.ElapsedSec / 60.0
        $y = $s.PrivateMb
        $sumX += $x
        $sumY += $y
        $sumXY += ($x * $y)
        $sumXX += ($x * $x)
    }
    $denom = ($n * $sumXX) - ($sumX * $sumX)
    if ([math]::Abs($denom) -lt 1e-9) { return 0.0 }
    return [math]::Round((($n * $sumXY) - ($sumX * $sumY)) / $denom, 3)
}

"timestamp_utc,elapsed_s,pid,private_mb,working_set_mb,virtual_mb,host_free_mb,growth_slope_mb_per_min" |
    Set-Content -Path $OutputCsv -Encoding UTF8

$startTime = [DateTime]::UtcNow
$samples = [System.Collections.Generic.List[object]]::new()
$peakPrivateMb = 0.0
$triggeredStop = $false

while ($true) {
    $proc = $null
    if ($ProcessId -gt 0) {
        $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    } else {
        $proc = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue | Select-Object -First 1
    }

    if ($null -eq $proc) {
        break
    }

    $now = [DateTime]::UtcNow
    $elapsed = [math]::Round(($now - $startTime).TotalSeconds, 2)
    $privateMb = [math]::Round($proc.PrivateMemorySize64 / 1MB, 2)
    $wsMb = [math]::Round($proc.WorkingSet64 / 1MB, 2)
    $virtMb = [math]::Round($proc.VirtualMemorySize64 / 1MB, 2)
    $hostFreeMb = Get-HostFreeMb

    if ($privateMb -gt $peakPrivateMb) {
        $peakPrivateMb = $privateMb
    }

    $samples.Add([PSCustomObject]@{
        ElapsedSec = $elapsed
        PrivateMb  = $privateMb
    })
    $slope = Compute-SlopeMbPerMin -Samples $samples

    $line = "{0},{1},{2},{3},{4},{5},{6},{7}" -f $now.ToString("o"), $elapsed, $proc.Id, $privateMb, $wsMb, $virtMb, $hostFreeMb, $slope
    Add-Content -Path $OutputCsv -Value $line -Encoding UTF8

    if ($MaxPrivateMb -gt 0 -and $privateMb -ge $MaxPrivateMb) {
        Write-Warning ("Memory watchdog triggered: PID {0} reached {1} MB private (>= {2} MB limit, slope {3} MB/min). Stopping process." -f $proc.Id, $privateMb, $MaxPrivateMb, $slope)
        try {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        } catch {}
        $triggeredStop = $true
        break
    }

    if ($MaxDurationSec -gt 0 -and $elapsed -ge $MaxDurationSec) {
        break
    }

    Start-Sleep -Milliseconds ([int]([math]::Max(100, $IntervalSec * 1000)))
}

$finalSlope = Compute-SlopeMbPerMin -Samples $samples
Write-Host ("memory-watchdog summary: samples={0} peak_private_mb={1} growth_slope_mb_per_min={2} csv={3}" -f $samples.Count, $peakPrivateMb, $finalSlope, $OutputCsv)

if ($triggeredStop) {
    exit 2
}
exit 0
