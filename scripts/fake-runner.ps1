#requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Action,
    [int]$ExitCode = 0,
    [switch]$Wait,
    [string]$EchoValue
)

$ErrorActionPreference = 'Stop'
switch ($Action) {
    'probe' { [Console]::Out.WriteLine('Synthetic adapter') }
    'warm' { [Console]::Out.WriteLine('{"kind":"warm-fixture","done":1,"total":1}') }
    'play' { [Console]::Out.WriteLine($EchoValue) }
    'data-path' { [Console]::Out.WriteLine([IO.Path]::GetTempPath()) }
    default { [Console]::Error.WriteLine('Unknown fake runner action'); exit 2 }
}
if ($Wait) { [Threading.Thread]::Sleep(30000) }
if ($ExitCode -ne 0) { [Console]::Error.WriteLine('Synthetic runner failure') }
exit $ExitCode
