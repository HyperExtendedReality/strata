#requires -Version 7.0
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'launcher-runtime.ps1')

function Assert($value, [string]$message) {
    if (-not $value) { throw $message }
}

function Wait-Fixture($job, [string]$action) {
    if (-not $job.Process.WaitForExit(5000)) { throw 'The fake runner timed out.' }
    $tasks = [Threading.Tasks.Task[]]@($job.Stdout, $job.Stderr)
    if (-not [Threading.Tasks.Task]::WaitAll($tasks, 5000)) { throw 'The fake runner output did not close.' }
    Receive-StrataRunner $job $action
}

$runner = Join-Path $PSHOME $(if ($IsWindows) { 'pwsh.exe' } else { 'pwsh' })
$root = Join-Path ([IO.Path]::GetTempPath()) ("Strata launcher fixture " + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($root)
$active = $null
try {
    $data = Join-Path $root 'data'
    $cache = Join-Path $root 'cache'
    $exe = Join-Path $root 'test title.exe'
    $titleSettings = @{ exe = $exe; name = 'Original fixture'; output = '640X480'; offline = $true }
    $plan = New-StrataLaunchPlan $titleSettings $runner $data $cache 'Automatic' 4GB 16GB
    Assert ($plan.protocolVersion -eq 1 -and $plan.preset -eq 'Memory Light') 'Low-memory preset not selected.'
    Assert ($plan.arguments[1] -ceq $exe -and $plan.arguments -contains '640x480') 'Launch arguments were changed.'
    Assert ($plan.arguments -contains '--offline' -and $plan.arguments -contains '4') 'Preset switches missing.'
    Assert ($plan.environment.STRATA_CACHE_DIR -ceq $cache) 'Cache path missing.'
    $headlessProfile = Join-Path $root 'profile.json'
    $titleSettings | ConvertTo-Json | Set-Content -LiteralPath $headlessProfile
    $headless = & (Join-Path $PSScriptRoot 'launcher.ps1') -DataRoot $data -CacheRoot $cache -Runner $runner -Plan $headlessProfile -Preset 'Balanced' |
        ConvertFrom-Json
    Assert ($headless.arguments[1] -ceq $exe -and -not [IO.Directory]::Exists($data)) 'Headless plan wrote data or lost arguments.'
    [void][IO.Directory]::CreateDirectory($data)
    $library = Join-Path $data 'titles.json'
    [IO.File]::WriteAllText($library, '{damaged')
    ConvertTo-Json -InputObject @($titleSettings) | Set-Content -LiteralPath "$library.bak"
    $preflight = & (Join-Path $PSScriptRoot 'launcher.ps1') -DataRoot $data -Runner $runner -Check
    Assert ($preflight.Titles -eq 1 -and $preflight.LibraryRecovery) 'The launcher did not read its last good library.'
    $titleSettings.output = '4294967296x480'
    $invalid = $false
    try { [void](New-StrataLaunchPlan $titleSettings $runner $data $cache) } catch { $invalid = $true }
    Assert $invalid 'Out-of-range window width was accepted.'

    $fixture = Join-Path $PSScriptRoot 'fake-runner.ps1'
    foreach ($action in @('play', 'probe', 'warm', 'data-path')) {
        $log = if ($action -in @('play', 'warm')) { Join-Path $root 'logs' } else { '' }
        $active = Start-StrataRunner $runner @('-NoProfile', '-File', $fixture, '-Action', $action, '-EchoValue', $exe) $root @{} $log
        $result = Wait-Fixture $active $action
        Assert ($result.state -eq 'succeeded' -and $result.protocolVersion -eq 1) "$action did not complete."
        if ($action -eq 'play') { Assert ($result.stdout.Trim() -ceq $exe) 'The runner did not receive the exact argument.' }
        if ($action -eq 'warm') { Assert (($result.stdout | ConvertFrom-Json).done -eq 1) 'Warm progress was lost.' }
        Close-StrataRunner $active
        $active = $null
    }

    $active = Start-StrataRunner $runner @('-NoProfile', '-File', $fixture, '-Action', 'probe', '-ExitCode', '3') $root
    $result = Wait-Fixture $active 'probe'
    Assert ($result.state -eq 'failed' -and $result.exitCode -eq 3 -and $result.stderr -match 'Synthetic runner failure') 'Runner failure details were lost.'
    Close-StrataRunner $active
    $active = Start-StrataRunner $runner @('-NoProfile', '-File', $fixture, '-Action', 'warm', '-Wait') $root @{
        STRATA_CACHE_DIR = $cache
    } (Join-Path $root 'logs')
    $deadline = [DateTime]::UtcNow.AddSeconds(5)
    while ([IO.FileInfo]::new($active.OutFile).Length -eq 0 -and [DateTime]::UtcNow -lt $deadline) {
        Start-Sleep -Milliseconds 50
    }
    Assert (-not $active.Process.HasExited -and (Get-Content -LiteralPath $active.OutFile -Raw) -match 'warm-fixture') 'Warm progress did not arrive while the runner was active.'
    Stop-StrataRunner $active
    $result = Wait-Fixture $active 'warm'
    Assert ($result.state -eq 'canceled') 'Runner cancellation was misclassified.'
    Close-StrataRunner $active
    $active = $null

    $installRoot = Join-Path $root 'installed'
    $packTool = Join-Path $PSScriptRoot 'package-release.ps1'
    $previous = $null
    foreach ($name in @('strata-cli', 'strata-cli.exe')) {
        $binary = Join-Path $root $name
        $package = Join-Path $root "$name.zip"
        [IO.File]::WriteAllText($binary, 'Synthetic portable runner')
        $built = & (Join-Path $PSScriptRoot 'package-release.ps1') -Runner $binary -Output $package
        $verified = & (Join-Path $PSScriptRoot 'package-release.ps1') -Verify $package
        Assert ($verified.verifiedFiles -eq $built.verifiedFiles -and $verified.verifiedFiles -ge 5) 'Portable package verification failed.'
        $archiveDigest = (Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash
        $installed = & $packTool -Install $package -ExpectedSha256 $archiveDigest -InstallRoot $installRoot
        Assert ([IO.File]::Exists((Join-Path $installed.releaseRoot $name))) 'Portable install is missing its runner.'
        if (-not $IsWindows -and $name -ceq 'strata-cli') {
            # Let the OS apply the current umask to a control file, including
            # masks that deliberately remove owner execute permission.
            $controlPath = Join-Path $root 'mode-control'
            $controlOptions = [IO.FileStreamOptions]::new()
            $controlOptions.Mode = [IO.FileMode]::CreateNew
            $controlOptions.Access = [IO.FileAccess]::Write
            $controlOptions.UnixCreateMode = [IO.UnixFileMode]0x1ed
            $control = [IO.FileStream]::new($controlPath, $controlOptions)
            $control.Dispose()
            $expectedExecute = [IO.File]::GetUnixFileMode($controlPath) -band [IO.UnixFileMode]0x49
            foreach ($executable in @('strata-cli', 'scripts/launch_linux.sh', 'scripts/check-host-runners.sh')) {
                $mode = [IO.File]::GetUnixFileMode((Join-Path $installed.releaseRoot $executable))
                Assert (($mode -band [IO.UnixFileMode]0x49) -eq $expectedExecute) "Installed executable has incorrect execute permissions: $executable"
            }
            $docMode = [IO.File]::GetUnixFileMode((Join-Path $installed.releaseRoot 'README.md'))
            Assert (($docMode -band [IO.UnixFileMode]::UserExecute) -eq 0) 'A non-executable package member became executable.'
        }
        $runnerFile = Join-Path $installed.releaseRoot $name
        $originalRunner = [IO.File]::ReadAllBytes($runnerFile)
        $selectionBefore = [IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json'))
        [IO.File]::WriteAllText($runnerFile, 'Modified portable runner')
        $invalid = $false
        try { [void](& $packTool -Install $package -ExpectedSha256 $archiveDigest -InstallRoot $installRoot) } catch { $invalid = $true }
        Assert $invalid 'Installer reused a modified release directory.'
        Assert ([Convert]::ToBase64String($selectionBefore) -ceq [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json')))) 'A modified release changed the selection.'
        [IO.File]::WriteAllBytes($runnerFile, $originalRunner)
        $extraFile = Join-Path $installed.releaseRoot 'docs/unlisted.dll'
        [IO.File]::WriteAllText($extraFile, 'unexpected library')
        $invalid = $false
        try { [void](& $packTool -Install $package -ExpectedSha256 $archiveDigest -InstallRoot $installRoot) } catch { $invalid = $true }
        Assert $invalid 'Installer reused a release containing an unlisted file.'
        Assert ([Convert]::ToBase64String($selectionBefore) -ceq [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json')))) 'An unlisted file changed the selection.'
        [IO.File]::Delete($extraFile)
        $extraDirectory = Join-Path $installed.releaseRoot 'unlisted-directory'
        [void][IO.Directory]::CreateDirectory($extraDirectory)
        $invalid = $false
        try { [void](& $packTool -Install $package -ExpectedSha256 $archiveDigest -InstallRoot $installRoot) } catch { $invalid = $true }
        Assert $invalid 'Installer reused a release containing an unlisted directory.'
        [IO.Directory]::Delete($extraDirectory)
        $reused = & $packTool -Install $package -ExpectedSha256 $archiveDigest -InstallRoot $installRoot
        Assert ($reused.active -ceq $installed.active) 'Installer could not reuse an intact release.'
        if ($previous) {
            $versions = Join-Path $installRoot 'releases'
            [void][IO.Directory]::CreateDirectory((Join-Path $versions '.pending-fixture'))
            $current = & $packTool -Current -InstallRoot $installRoot
            Assert ($current.active -ceq $installed.active) 'Interrupted extraction changed the selected runner.'
        }
        [IO.File]::Copy($package, $package.Replace('.zip', '-clean.zip'), $true)
        $cleanDigest = $archiveDigest
        $cleanActive = $installed.active
        $zip = [IO.Compression.ZipFile]::Open($package, 'Update')
        try { [void]$zip.CreateEntry('unlisted.txt') } finally { $zip.Dispose() }
        $invalid = $false
        try { [void](& (Join-Path $PSScriptRoot 'package-release.ps1') -Verify $package) } catch { $invalid = $true }
        Assert $invalid 'Verifier accepted an unlisted package entry.'
        $invalid = $false
        try { [void](& $packTool -Install $package -ExpectedSha256 $archiveDigest -InstallRoot $installRoot) } catch { $invalid = $true }
        Assert $invalid 'Installer accepted an archive altered since hashing.'
        if ($previous) {
            $current = & $packTool -Current -InstallRoot $installRoot
            Assert ($current.active -ceq $installed.active) 'Integrity failure changed the selected runner.'
            $rollback = & $packTool -Rollback -InstallRoot $installRoot
            Assert ($rollback.active -ceq $previous.active) 'Rollback did not select the previous runner.'
        }
        $previous = $installed
    }

    # A package cannot contain both a file and a child of that file. The
    # standalone verifier and installer must agree, including case variants.
    $collisionPackage = Join-Path $root 'collision.zip'
    $zip = [IO.Compression.ZipFile]::Open($collisionPackage, 'Create')
    try {
        $emptyHash = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
        [void]$zip.CreateEntry('a')
        [void]$zip.CreateEntry('A/b')
        $manifest = $zip.CreateEntry('SHA256SUMS.txt')
        $writer = [IO.StreamWriter]::new($manifest.Open(), [Text.UTF8Encoding]::new($false))
        try { $writer.Write("$emptyHash  a`n$emptyHash  A/b`n") } finally { $writer.Dispose() }
    } finally { $zip.Dispose() }
    $invalid = $false
    try { [void](& $packTool -Verify $collisionPackage) } catch { $invalid = $true }
    Assert $invalid 'Verifier accepted colliding file and directory entries.'
    $before = [IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json'))
    $invalid = $false
    try {
        [void](& $packTool -Install $collisionPackage -ExpectedSha256 (Get-FileHash $collisionPackage -Algorithm SHA256).Hash -InstallRoot $installRoot)
    } catch { $invalid = $true }
    Assert $invalid 'Installer accepted colliding file and directory entries.'
    Assert ([Convert]::ToBase64String($before) -ceq [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json')))) 'Failed extraction changed the selection.'
    $pending = @(Get-ChildItem -LiteralPath (Join-Path $installRoot 'releases') -Force -Filter '.pending-*' | Where-Object Name -ne '.pending-fixture')
    Assert ($pending.Count -eq 0) 'Failed extraction left its staging directory behind.'

    $manyPackage = Join-Path $root 'many.zip'
    $zip = [IO.Compression.ZipFile]::Open($manyPackage, 'Create')
    try { for ($i = 0; $i -lt 4097; $i++) { [void]$zip.CreateEntry("entry$i") } } finally { $zip.Dispose() }
    $invalid = $false
    try { [void](& $packTool -Verify $manyPackage) } catch { $invalid = $true }
    Assert $invalid 'Verifier accepted too many archive entries.'

    $largeManifestPackage = Join-Path $root 'large-manifest.zip'
    $zip = [IO.Compression.ZipFile]::Open($largeManifestPackage, 'Create')
    try {
        $manifest = $zip.CreateEntry('SHA256SUMS.txt')
        $stream = $manifest.Open()
        try {
            $bytes = [byte[]]::new(1MB + 1)
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
    } finally { $zip.Dispose() }
    $invalid = $false
    try { [void](& $packTool -Verify $largeManifestPackage) } catch { $invalid = $true }
    Assert $invalid 'Verifier accepted an oversized checksum manifest.'

    # A highly compressible member whose expanded size exceeds the limit is
    # rejected before extraction, and the selection is unchanged.
    $ratioPackage = Join-Path $root 'high-ratio.zip'
    $zip = [IO.Compression.ZipFile]::Open($ratioPackage, 'Create')
    try {
        $entry = $zip.CreateEntry('zeros.bin', [IO.Compression.CompressionLevel]::Optimal)
        $stream = $entry.Open()
        try {
            $bytes = [byte[]]::new(1MB)
            for ($i = 0; $i -lt 4; $i++) { $stream.Write($bytes, 0, $bytes.Length) }
        } finally { $stream.Dispose() }
        $manifest = $zip.CreateEntry('SHA256SUMS.txt')
        $writer = [IO.StreamWriter]::new($manifest.Open(), [Text.UTF8Encoding]::new($false))
        try { $writer.Write("$('0' * 64)  zeros.bin`n") } finally { $writer.Dispose() }
    } finally { $zip.Dispose() }
    Assert ([IO.FileInfo]::new($ratioPackage).Length -lt 64KB) 'High-ratio fixture did not compress.'
    $before = [IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json'))
    $env:STRATA_RELEASE_MAX_EXPANDED_BYTES = [string]2MB
    try {
        $invalid = $false
        try { [void](& $packTool -Verify $ratioPackage) } catch { $invalid = $_.Exception.Message -match 'expanded size limit' }
        Assert $invalid 'Verifier accepted a member above the expanded size limit.'
        $invalid = $false
        try {
            [void](& $packTool -Install $ratioPackage -ExpectedSha256 (Get-FileHash $ratioPackage -Algorithm SHA256).Hash -InstallRoot $installRoot)
        } catch { $invalid = $_.Exception.Message -match 'expanded size limit' }
        Assert $invalid 'Installer accepted a member above the expanded size limit.'
    } finally { Remove-Item Env:STRATA_RELEASE_MAX_EXPANDED_BYTES }
    Assert ([Convert]::ToBase64String($before) -ceq [Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $installRoot 'current.json')))) 'Oversized package changed the selection.'

    # Staging left by an interrupted install (process killed mid-extraction)
    # and an interrupted selection write are removed by the next install,
    # which still selects the intact release.
    $versions = Join-Path $installRoot 'releases'
    $interrupted = Join-Path $versions '.pending-interrupted'
    [void][IO.Directory]::CreateDirectory((Join-Path $interrupted 'docs'))
    [IO.File]::WriteAllText((Join-Path $interrupted 'docs/partial.md'), 'partial')
    $staleSelection = Join-Path $installRoot 'current.json.0123.tmp'
    [IO.File]::WriteAllText($staleSelection, '{')
    $current = & $packTool -Current -InstallRoot $installRoot
    $reinstalled = & $packTool -Install $package.Replace('.zip', '-clean.zip') -ExpectedSha256 $cleanDigest -InstallRoot $installRoot
    Assert (-not [IO.Directory]::Exists($interrupted) -and -not [IO.Directory]::Exists((Join-Path $versions '.pending-fixture'))) 'Interrupted staging was not removed.'
    Assert (-not [IO.File]::Exists($staleSelection)) 'Interrupted selection write was not removed.'
    Assert ($reinstalled.active -ceq $cleanActive) 'Recovery install selected the wrong release.'
    Assert ($current.active -cne '') 'Current selection was lost.'

    $privateLog = Join-Path $root 'secret-user.log'
    $bundle = Join-Path $root 'support.zip'
    [IO.File]::WriteAllLines($privateLog, @('[WARN] C:\Users\secret-user', 'TOKEN=secret-token'))
    [void](& (Join-Path $PSScriptRoot 'support-bundle.ps1') -Log $privateLog -Output $bundle)
    $zip = [IO.Compression.ZipFile]::OpenRead($bundle)
    try {
        $reader = [IO.StreamReader]::new($zip.GetEntry('support-summary.json').Open())
        try { $body = $reader.ReadToEnd() } finally { $reader.Dispose() }
        Assert ($body -notmatch 'secret-(user|token)' -and ($body | ConvertFrom-Json).logInventory[0].lineCounts.warnings -eq 1) 'Support bundle redaction or inventory failed.'
    } finally { $zip.Dispose() }
    Write-Host 'Launcher, portable release and support bundle fixtures passed.'
} finally {
    if ($active) {
        try { Stop-StrataRunner $active } finally { Close-StrataRunner $active }
    }
    $resolved = [IO.Path]::GetFullPath($root)
    $tempRoot = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath([IO.Path]::GetTempPath()))
    if ([IO.Path]::GetDirectoryName($resolved) -eq $tempRoot -and
        [IO.Path]::GetFileName($resolved) -match '^Strata launcher fixture [0-9a-f]{32}$') {
        [IO.Directory]::Delete($resolved, $true)
    }
}
