# Shared by the Windows launcher and its headless tests.

function New-StrataLaunchPlan {
    param(
        [Collections.IDictionary]$TitleSettings,
        [string]$DefaultRunner,
        [string]$DataRoot,
        [string]$CacheRoot,
        [ValidateSet('Automatic', 'Balanced', 'Memory Light', 'Max FPS')]
        [string]$Preset = 'Automatic',
        [Nullable[long]]$DedicatedVramBytes,
        [Nullable[long]]$TotalRamBytes
    )

    $exe = [string]$TitleSettings.exe
    if (-not [IO.Path]::IsPathFullyQualified($exe)) {
        throw 'The title executable must use an absolute path.'
    }
    $executable = if ($TitleSettings.runner) { [string]$TitleSettings.runner } else { $DefaultRunner }
    if (-not $executable -or -not [IO.Path]::IsPathFullyQualified($executable)) {
        throw 'Choose a built Strata runner using an absolute path.'
    }
    $console = if ($TitleSettings.console) { [string]$TitleSettings.console } else { 'series-x' }
    if ($console -notin @('series-x', 'series-s')) { throw 'Choose a supported console profile.' }
    $output = ([string]$TitleSettings.output).Trim()
    if ($output) {
        $width = [uint32]0
        $height = [uint32]0
        if ($output -notmatch '^([1-9][0-9]*)[xX]([1-9][0-9]*)$' -or
            -not [uint32]::TryParse($Matches[1], [ref]$width) -or
            -not [uint32]::TryParse($Matches[2], [ref]$height)) {
            throw 'Enter a window size such as 1920x1080.'
        }
        $output = "${width}x${height}"
    }

    if ($TitleSettings.preset -and $TitleSettings.preset -notin @('Automatic', 'Balanced', 'Memory Light', 'Max FPS')) {
        throw 'Choose a supported launch preset.'
    }
    if ($Preset -eq 'Automatic' -and $TitleSettings.preset) { $Preset = [string]$TitleSettings.preset }
    if ($Preset -eq 'Automatic') {
        $Preset = if (($DedicatedVramBytes -gt 0 -and $DedicatedVramBytes -le 6GB) -or
            ($TotalRamBytes -gt 0 -and $TotalRamBytes -le 16GB)) { 'Memory Light' } else { 'Balanced' }
    }

    $vram = if ($TitleSettings.vram) { [string]$TitleSettings.vram } else { 'Automatic' }
    if ($vram -notin @('Automatic', '4', '8', '12')) { throw 'Choose a supported VRAM budget.' }
    if ($vram -eq 'Automatic' -and $Preset -eq 'Memory Light') { $vram = '4' }

    $arguments = @('run', $exe, '--window', '--console', $console, '--data-root', $DataRoot)
    if ($output) { $arguments += @('--output', $output) }
    if ($vram -ne 'Automatic') { $arguments += @('--vram-budget-gib', $vram) }
    foreach ($setting in @('uncapped', 'offline')) {
        if ($null -ne $TitleSettings[$setting] -and $TitleSettings[$setting] -isnot [bool]) {
            throw "The '$setting' launch setting must be a Boolean."
        }
    }
    if ($TitleSettings.uncapped -or $Preset -eq 'Max FPS') { $arguments += '--uncapped-present' }
    if ($TitleSettings.offline) { $arguments += '--offline' }
    [pscustomobject]@{
        protocolVersion = 1
        kind = 'launch-plan'
        runner = $executable
        arguments = $arguments
        environment = @{ STRATA_CACHE_DIR = $CacheRoot }
        preset = $Preset
    }
}

function Start-StrataRunner {
    param(
        [string]$Executable,
        [string[]]$Arguments,
        [string]$WorkingDirectory,
        [Collections.IDictionary]$Environment = @{},
        [string]$LogDirectory
    )

    if (-not [IO.File]::Exists($Executable)) { throw 'The selected Strata runner could not be found.' }
    $info = [Diagnostics.ProcessStartInfo]::new([IO.Path]::GetFullPath($Executable))
    $info.WorkingDirectory = $WorkingDirectory
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    foreach ($key in $Environment.Keys) { $info.Environment[$key] = [string]$Environment[$key] }

    $job = [pscustomobject]@{
        Process = $null; Stdout = $null; Stderr = $null
        OutStream = $null; ErrStream = $null; OutFile = $null; ErrFile = $null
        Canceled = $false
    }
    try {
        if ($LogDirectory) {
            [void][IO.Directory]::CreateDirectory($LogDirectory)
            $prefix = Join-Path $LogDirectory ([Guid]::NewGuid().ToString('N'))
            $job.OutFile = "$prefix.stdout.log"
            $job.ErrFile = "$prefix.stderr.log"
            $job.OutStream = [IO.FileStream]::new($job.OutFile, 'CreateNew', 'Write', 'Read', 1, [IO.FileOptions]::Asynchronous)
            $job.ErrStream = [IO.FileStream]::new($job.ErrFile, 'CreateNew', 'Write', 'Read', 1, [IO.FileOptions]::Asynchronous)
        }
        $job.Process = [Diagnostics.Process]::Start($info)
        if ($LogDirectory) {
            $job.Stdout = $job.Process.StandardOutput.BaseStream.CopyToAsync($job.OutStream)
            $job.Stderr = $job.Process.StandardError.BaseStream.CopyToAsync($job.ErrStream)
        } else {
            $job.Stdout = $job.Process.StandardOutput.ReadToEndAsync()
            $job.Stderr = $job.Process.StandardError.ReadToEndAsync()
        }
        $job
    } catch {
        try { Stop-StrataRunner $job } finally { Close-StrataRunner $job }
        throw
    }
}

function Stop-StrataRunner($Job) {
    if ($Job.Process -and -not $Job.Process.HasExited) {
        try {
            $Job.Process.Kill($true)
            $Job.Canceled = $true
        } catch [InvalidOperationException] {
            if (-not $Job.Process.HasExited) { throw }
        }
    }
}

function Close-StrataRunner($Job) {
    if ($Job.OutStream) { $Job.OutStream.Dispose() }
    if ($Job.ErrStream) { $Job.ErrStream.Dispose() }
    if ($Job.Process) { $Job.Process.Dispose() }
}

function Receive-StrataRunner(
    $Job,
    [ValidateSet('play', 'probe', 'warm', 'data-path', 'test')][string]$Action
) {
    if (-not $Job.Process.HasExited -or -not $Job.Stdout.IsCompleted -or -not $Job.Stderr.IsCompleted) { return }

    $stdout = $Job.Stdout.GetAwaiter().GetResult()
    $stderr = $Job.Stderr.GetAwaiter().GetResult()
    if ($Job.OutFile) {
        $Job.OutStream.Dispose()
        $Job.ErrStream.Dispose()
        $stdout = (Get-Content -LiteralPath $Job.OutFile -Tail 300) -join [Environment]::NewLine
        $stderr = (Get-Content -LiteralPath $Job.ErrFile -Tail 300) -join [Environment]::NewLine
    }
    $exitCode = $Job.Process.ExitCode
    [pscustomobject]@{
        protocolVersion = 1
        kind = 'runner-completion'
        action = $Action
        state = if ($Job.Canceled) { 'canceled' } elseif ($exitCode -eq 0) { 'succeeded' } else { 'failed' }
        exitCode = $exitCode
        stdout = [string]$stdout
        stderr = [string]$stderr
    }
}
