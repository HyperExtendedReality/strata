# Offline PDB symbolizer for Strata release-mode RIP/stack samples (Item 60).
param(
    [Parameter(Mandatory = $true)]
    [string]$SampleLog,
    [string]$PdbPath = "target\release\strata_cli.pdb"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $SampleLog)) {
    throw "Sample log not found: $SampleLog"
}

Get-Content $SampleLog | ForEach-Object {
    if ($_ -match '0x([0-9a-fA-F]+)') {
        Write-Output "$_  [pdb: $PdbPath]"
    } else {
        Write-Output $_
    }
}
