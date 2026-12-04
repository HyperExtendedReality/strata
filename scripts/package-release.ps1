#requires -Version 7.0
[CmdletBinding(DefaultParameterSetName = 'Create')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Create')]
    [string]$Runner,
    [Parameter(Mandatory, ParameterSetName = 'Create')]
    [string]$Output,
    [Parameter(Mandatory, ParameterSetName = 'Verify')]
    [string]$Verify,
    [Parameter(Mandatory, ParameterSetName = 'Install')]
    [string]$Install,
    [Parameter(Mandatory, ParameterSetName = 'Install')]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string]$ExpectedSha256,
    [Parameter(Mandatory, ParameterSetName = 'Install')]
    [Parameter(Mandatory, ParameterSetName = 'Rollback')]
    [Parameter(Mandatory, ParameterSetName = 'Current')]
    [string]$InstallRoot,
    [Parameter(Mandatory, ParameterSetName = 'Rollback')]
    [switch]$Rollback,
    [Parameter(Mandatory, ParameterSetName = 'Current')]
    [switch]$Current
)
$ErrorActionPreference = 'Stop'

function Get-Sha256([IO.Stream]$stream) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream)).ToLowerInvariant()
}

# Limits apply to uncompressed data, including the checksum manifest.
$maxPackageEntries = 4096
$maxPackageEntryBytes = 2GB
$maxPackageBytes = 8GB
$maxEntryNameBytes = 512
# Free space kept beyond the expanded release so installation cannot fill the volume.
$minFreeHeadroomBytes = 256MB
# Tests may lower (never raise) the expanded-size limit to exercise it cheaply.
if ($env:STRATA_RELEASE_MAX_EXPANDED_BYTES) {
    $override = [long]$env:STRATA_RELEASE_MAX_EXPANDED_BYTES
    if ($override -gt 0 -and $override -lt $maxPackageBytes) {
        $maxPackageBytes = $override
        $maxPackageEntryBytes = [Math]::Min($maxPackageEntryBytes, $override)
    }
}

function Copy-BoundedEntry([IO.Compression.ZipArchiveEntry]$entry, [IO.Stream]$destination) {
    $inputStream = $entry.Open()
    $hash = [Security.Cryptography.IncrementalHash]::CreateHash([Security.Cryptography.HashAlgorithmName]::SHA256)
    $buffer = [byte[]]::new(65536)
    [long]$total = 0
    try {
        while (($count = $inputStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $total += $count
            if ($total -gt $entry.Length -or $total -gt $maxPackageEntryBytes) {
                throw "Expanded package entry exceeds its declared size: '$($entry.FullName)'."
            }
            $hash.AppendData($buffer, 0, $count)
            if ($null -ne $destination) { $destination.Write($buffer, 0, $count) }
        }
        if ($total -ne $entry.Length) { throw "Truncated package entry '$($entry.FullName)'." }
        [Convert]::ToHexString($hash.GetHashAndReset()).ToLowerInvariant()
    } finally { $hash.Dispose(); $inputStream.Dispose() }
}

function Assert-Package([string]$path, [string]$expectedDigest, [string]$extractTo, [string]$verifyInstalled) {
    $archive = [IO.File]::Open($path, 'Open', 'Read', 'Read')
    $zip = $null
    try {
        # Stored members are at most their expanded size, plus bounded headers.
        if ($archive.Length -gt $maxPackageBytes + $maxPackageEntries * 1KB) {
            throw 'Release archive file exceeds the size limit.'
        }
        if ($expectedDigest) {
            if ((Get-Sha256 $archive) -cne $expectedDigest) {
                throw 'Release archive digest does not match the expected SHA-256.'
            }
            $archive.Position = 0
        }
        $zip = [IO.Compression.ZipArchive]::new($archive, 'Read', $true)
        if ($zip.Entries.Count -gt $maxPackageEntries) { throw 'Release archive has too many entries.' }
        [long]$expandedBytes = 0
        $files = [Collections.Generic.Dictionary[string, IO.Compression.ZipArchiveEntry]]::new([StringComparer]::OrdinalIgnoreCase)
        foreach ($entry in $zip.Entries) {
            if ($entry.Length -gt $maxPackageEntryBytes -or $entry.Length -gt ($maxPackageBytes - $expandedBytes)) {
                throw 'Release archive exceeds the expanded size limit.'
            }
            $expandedBytes += $entry.Length
            if ([Text.Encoding]::UTF8.GetByteCount($entry.FullName) -gt $maxEntryNameBytes) {
                throw 'Release archive entry name is too long.'
            }
            $unixType = ($entry.ExternalAttributes -shr 28) -band 15
            if ($unixType -notin @(0, 8) -or
                ($entry.FullName -split '/') -match '(^\.|\.$|^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|$))' -or
                $entry.FullName -cnotmatch '^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$' -or
                -not $files.TryAdd($entry.FullName, $entry)) {
                throw "Invalid or duplicate package entry '$($entry.FullName)'."
            }
        }
        # Every entry is a regular file. A file cannot also be a parent
        # directory, regardless of case on the destination filesystem.
        foreach ($name in $files.Keys) {
            $parent = $name
            while (($separator = $parent.LastIndexOf('/')) -ge 0) {
                $parent = $parent.Substring(0, $separator)
                if ($files.ContainsKey($parent)) {
                    throw "Package file conflicts with a parent directory: '$name'."
                }
            }
        }
        $manifest = $null
        if (-not $files.TryGetValue('SHA256SUMS.txt', [ref]$manifest) -or $manifest.Length -gt 1MB) {
            throw 'The release checksum manifest is missing or exceeds 1 MiB.'
        }

        # Enforce the actual expanded length before allowing StreamReader to
        # buffer arbitrary lines from an untrusted manifest.
        $manifestBuffer = [IO.MemoryStream]::new()
        try {
            [void](Copy-BoundedEntry $manifest $manifestBuffer)
            $manifestBuffer.Position = 0
        } catch {
            $manifestBuffer.Dispose()
            throw
        }
        $reader = [IO.StreamReader]::new($manifestBuffer)
        $verified = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
        try {
            while ($null -ne ($line = $reader.ReadLine())) {
                if ($line -cnotmatch '^([a-f0-9]{64})  (\S+)$') { throw 'Malformed release checksum manifest.' }
                $digest = $Matches[1]
                $member = $Matches[2]
                $entry = $null
                if ($member -ieq 'SHA256SUMS.txt' -or -not $verified.Add($member) -or
                    -not $files.TryGetValue($member, [ref]$entry) -or $entry.FullName -cne $member) {
                    throw "Invalid manifest entry '$member'."
                }
                if ((Copy-BoundedEntry $entry $null) -cne $digest) { throw "Checksum mismatch for '$member'." }
            }
        } finally { $reader.Dispose() }
        if ($verified.Count -ne $files.Count - 1 -or $verified.Count -eq 0) {
            throw 'The release manifest must cover every package member.'
        }
        if ($verifyInstalled) {
            # The digest names the archive, not the contents of a directory that
            # may have been damaged or modified since its first installation.
            # Never select that directory again without checking its members.
            if (([IO.File]::GetAttributes($verifyInstalled) -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw 'Installed release root is a reparse point.'
            }
            # Only archive members and their parent directories belong to a
            # release. Extra files can affect executable or library loading.
            $expectedFiles = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
            $expectedDirectories = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
            foreach ($entry in $zip.Entries) {
                [void]$expectedFiles.Add($entry.FullName)
                $name = $entry.FullName
                while (($separator = $name.LastIndexOf('/')) -ge 0) {
                    $name = $name.Substring(0, $separator)
                    [void]$expectedDirectories.Add($name)
                }
            }
            $directories = [Collections.Generic.Stack[string]]::new()
            $directories.Push('')
            while ($directories.Count -gt 0) {
                $relative = $directories.Pop()
                $folder = if ($relative) { Join-Path $verifyInstalled $relative } else { $verifyInstalled }
                foreach ($item in [IO.Directory]::EnumerateFileSystemEntries($folder)) {
                    $member = if ($relative) { $relative + '/' + [IO.Path]::GetFileName($item) } else { [IO.Path]::GetFileName($item) }
                    $attributes = [IO.File]::GetAttributes($item)
                    if (($attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                        throw "Installed release contains a reparse point: '$member'."
                    }
                    if (($attributes -band [IO.FileAttributes]::Directory) -ne 0) {
                        if (-not $expectedDirectories.Contains($member)) { throw "Unexpected installed release directory: '$member'." }
                        $directories.Push($member)
                    } elseif (-not $expectedFiles.Contains($member)) {
                        throw "Unexpected installed release file: '$member'."
                    }
                }
            }
            foreach ($entry in $zip.Entries) {
                $parts = $entry.FullName.Split('/')
                $target = $verifyInstalled
                foreach ($part in $parts) {
                    $target = Join-Path $target $part
                    if (([IO.File]::GetAttributes($target) -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                        throw "Installed release contains a reparse point: '$($entry.FullName)'."
                    }
                }
                $installed = [IO.File]::Open($target, 'Open', 'Read', 'Read')
                try {
                    if ($installed.Length -ne $entry.Length -or
                        (Get-Sha256 $installed) -cne (Copy-BoundedEntry $entry $null)) {
                        throw "Installed release member does not match package: '$($entry.FullName)'."
                    }
                } finally { $installed.Dispose() }
            }
        }
        if ($extractTo) {
            [void][IO.Directory]::CreateDirectory($extractTo)
            # Refuse up front rather than failing midway with a full volume;
            # a later write failure still removes the staging directory.
            $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($extractTo)))
            if ($drive.AvailableFreeSpace -lt $expandedBytes + $minFreeHeadroomBytes) {
                throw "Not enough free space to install the release ($expandedBytes bytes plus headroom required)."
            }
            foreach ($entry in $zip.Entries) {
                $target = Join-Path $extractTo $entry.FullName
                [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target))
                if ($IsWindows) {
                    $outputStream = [IO.File]::Open($target, 'CreateNew', 'Write', 'None')
                } else {
                    # Request the ZIP's execute bits when creating the file.
                    # The OS applies umask atomically to the requested mode.
                    $archiveMode = ($entry.ExternalAttributes -shr 16) -band 0x1ff
                    $options = [IO.FileStreamOptions]::new()
                    $options.Mode = [IO.FileMode]::CreateNew
                    $options.Access = [IO.FileAccess]::Write
                    $options.Share = [IO.FileShare]::None
                    $options.UnixCreateMode = [IO.UnixFileMode](0x1b6 -bor ($archiveMode -band 0x49))
                    $outputStream = [IO.FileStream]::new($target, $options)
                }
                try { [void](Copy-BoundedEntry $entry $outputStream) } finally { $outputStream.Dispose() }
            }
        }
        [pscustomobject]@{ schemaVersion = 1; verifiedFiles = $verified.Count; package = $path }
    } finally {
        if ($zip) { $zip.Dispose() }
        $archive.Dispose()
    }
}

if ($Verify) { Assert-Package ([IO.Path]::GetFullPath($Verify)); return }

function Write-ReleaseSelection([string]$path, [string]$active, [string]$previous) {
    $temporary = "$path.$([Guid]::NewGuid().ToString('N')).tmp"
    try {
        $selection = @{ schemaVersion = 1; active = $active; previous = $previous }
        $stream = [IO.File]::Open($temporary, 'CreateNew')
        try {
            $bytes = [Text.Encoding]::UTF8.GetBytes(($selection | ConvertTo-Json))
            $stream.Write($bytes)
            $stream.Flush($true)
        } finally { $stream.Dispose() }
        [IO.File]::Move($temporary, $path, $true)
    } finally {
        if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) }
    }
}

if ($InstallRoot) {
    $root = [IO.Path]::GetFullPath($InstallRoot)
    $versions = Join-Path $root 'releases'
    [void][IO.Directory]::CreateDirectory($versions)
    $selectionPath = Join-Path $root 'current.json'
    $lockPath = Join-Path $root 'update.lock'
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
    try {
        $selection = if ([IO.File]::Exists($selectionPath)) {
            if ([IO.FileInfo]::new($selectionPath).Length -gt 64KB) { throw 'The release selection file is invalid.' }
            Get-Content -LiteralPath $selectionPath -Raw | ConvertFrom-Json -AsHashtable
        }
        if ($null -ne $selection -and ($selection.schemaVersion -ne 1 -or
            $selection.active -cnotmatch '^[0-9a-f]{64}$' -or
            ($selection.previous -and $selection.previous -cnotmatch '^[0-9a-f]{64}$'))) {
            throw 'The release selection file is invalid.'
        }
        $active = if ($selection) { [string]$selection.active } else { '' }
        if ($Install) {
            # Holding the lock, no other installer is running: staging left by
            # an interrupted install or selection write is incomplete and unused.
            foreach ($stale in [IO.Directory]::EnumerateDirectories($versions, '.pending-*')) {
                if (([IO.File]::GetAttributes($stale) -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                    [IO.Directory]::Delete($stale)
                } else {
                    [IO.Directory]::Delete($stale, $true)
                }
            }
            foreach ($stale in [IO.Directory]::EnumerateFiles($root, 'current.json.*.tmp')) {
                [IO.File]::Delete($stale)
            }
            $archive = [IO.Path]::GetFullPath($Install)
            $digest = $ExpectedSha256.ToLowerInvariant()
            $destination = Join-Path $versions $digest
            $pending = if (-not [IO.Directory]::Exists($destination)) {
                Join-Path $versions ('.pending-' + [Guid]::NewGuid().ToString('N'))
            }
            try {
                $installedToCheck = if ($pending) { '' } else { $destination }
                [void](Assert-Package $archive $digest $pending $installedToCheck)
                if ($pending) { [IO.Directory]::Move($pending, $destination) }
            } finally {
                if ($pending -and [IO.Directory]::Exists($pending)) {
                    [IO.Directory]::Delete($pending, $true)
                }
            }
            if ($active -cne $digest) { Write-ReleaseSelection $selectionPath $digest $active }
            $active = $digest
        } elseif ($Rollback) {
            if (-not $selection.previous -or -not [IO.Directory]::Exists((Join-Path $versions $selection.previous))) {
                throw 'No previous installed runner is available for rollback.'
            }
            Write-ReleaseSelection $selectionPath $selection.previous $active
            $active = $selection.previous
        }
        if (-not $active) { throw 'No release is selected.' }
        $path = Join-Path $versions $active
        if (-not [IO.Directory]::Exists($path)) { throw 'The selected release directory is missing.' }
        [pscustomobject]@{ schemaVersion = 1; active = $active; releaseRoot = $path }
    } finally { $lock.Dispose() }
    return
}

$runnerPath = [IO.Path]::GetFullPath($Runner)
if (-not [IO.File]::Exists($runnerPath)) { throw 'Build strata-cli before packaging.' }
$outputPath = [IO.Path]::GetFullPath($Output)
$windowsRunner = [IO.Path]::GetExtension($runnerPath) -ieq '.exe'
$members = [ordered]@{
    'LICENSE' = Join-Path $PSScriptRoot '../LICENSE'
    'README.md' = Join-Path $PSScriptRoot '../README.md'
    'VERIFY.md' = Join-Path $PSScriptRoot '../VERIFY.md'
    'THIRD_PARTY_NOTICES.md' = Join-Path $PSScriptRoot '../THIRD_PARTY_NOTICES.md'
    'docs/launcher.md' = Join-Path $PSScriptRoot '../docs/launcher.md'
    'scripts/package-release.ps1' = Join-Path $PSScriptRoot 'package-release.ps1'
    'scripts/support-bundle.ps1' = Join-Path $PSScriptRoot 'support-bundle.ps1'
}
if ($windowsRunner) {
    $members['strata-cli.exe'] = $runnerPath
    $members['scripts/launcher.ps1'] = Join-Path $PSScriptRoot 'launcher.ps1'
    $members['scripts/launcher-runtime.ps1'] = Join-Path $PSScriptRoot 'launcher-runtime.ps1'
} else {
    $members['strata-cli'] = $runnerPath
    $members['scripts/launch_linux.sh'] = Join-Path $PSScriptRoot 'launch_linux.sh'
    $members['scripts/check-host-runners.sh'] = Join-Path $PSScriptRoot 'check-host-runners.sh'
}

[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($outputPath))
$temporary = "$outputPath.$([Guid]::NewGuid().ToString('N')).tmp"
try {
    $zip = [IO.Compression.ZipFile]::Open($temporary, 'Create')
    try {
        $checksums = [Collections.Generic.List[string]]::new()
        foreach ($name in $members.Keys) {
            $entry = $zip.CreateEntry($name)
            $entry.LastWriteTime = [DateTimeOffset]::new(2000, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
            if ($name -in @('strata-cli', 'scripts/launch_linux.sh', 'scripts/check-host-runners.sh')) {
                # ZIP stores the POSIX file type and permissions in the high half of the attributes.
                $entry.ExternalAttributes = [int]::MinValue -bor (0x1ed -shl 16)
            }
            $stream = [IO.File]::OpenRead($members[$name])
            try {
                $checksums.Add("$(Get-Sha256 $stream)  $name")
                $stream.Position = 0
                $destination = $entry.Open()
                try { $stream.CopyTo($destination) } finally { $destination.Dispose() }
            } finally { $stream.Dispose() }
        }
        $manifest = $zip.CreateEntry('SHA256SUMS.txt')
        $manifest.LastWriteTime = [DateTimeOffset]::new(2000, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
        $writer = [IO.StreamWriter]::new($manifest.Open())
        try { $writer.Write(($checksums -join "`n") + "`n") } finally { $writer.Dispose() }
    } finally { $zip.Dispose() }
    $result = Assert-Package $temporary
    [IO.File]::Move($temporary, $outputPath, $false)
    $result.package = $outputPath
    $result
} finally {
    if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) }
}
