#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string[]]$Log,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'

# Construct an allowlisted report. Raw log text, filenames and environment variables
# are excluded by construction, including strings a guest can place in the log.
$inventory = [Collections.Generic.List[object]]::new()
foreach ($path in $Log) {
    $file = Get-Item -LiteralPath $path
    if ($file -isnot [IO.FileInfo] -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'Select a regular local log file.'
    }
    if ($file.Length -gt 64MB) { throw 'A selected log exceeds 64 MiB.' }
    $counts = [ordered]@{ info = 0; warnings = 0; failures = 0; skipped = 0; other = 0 }
    foreach ($line in [IO.File]::ReadLines($file.FullName)) {
        switch -Regex ($line) {
            '^\[(OK|INFO)\]' { $counts.info++; break }
            '^\[(WARN|WARNING)\]' { $counts.warnings++; break }
            '^\[(FAIL|ERROR)\]' { $counts.failures++; break }
            '^(\[SKIP(PED)?\]|SKIPPED\b)' { $counts.skipped++; break }
            default { $counts.other++ }
        }
    }
    $inventory.Add([pscustomobject]@{ input = $inventory.Count + 1; lineCounts = $counts })
}

$outputPath = [IO.Path]::GetFullPath($Output)
[void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($outputPath))
$temporary = "$outputPath.$([Guid]::NewGuid().ToString('N')).tmp"
try {
    $zip = [IO.Compression.ZipFile]::Open($temporary, 'Create')
    try {
        $writer = [IO.StreamWriter]::new($zip.CreateEntry('support-summary.json').Open())
        try {
            $writer.Write((ConvertTo-Json -Depth 6 -InputObject @{
                schemaVersion = 1
                logInventory = $inventory.ToArray()
            }))
        } finally { $writer.Dispose() }
    } finally { $zip.Dispose() }
    [IO.File]::Move($temporary, $outputPath, $false)
    $outputPath
} finally {
    if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) }
}
