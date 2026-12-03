# Use the native exit codes for the preflight and test result even when this
# script is called from a shell that turns nonzero exit codes into errors.
$PSNativeCommandUseErrorActionPreference = $false
$cargo = Get-Command cargo -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
$validator = Get-Command spirv-val -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $cargo -or -not $validator) {
    [Console]::Error.WriteLine('Test preflight failed. Put cargo and spirv-val on PATH.')
    exit 2
}

& $validator.Source --version
if ($LASTEXITCODE -ne 0) {
    [Console]::Error.WriteLine('Test preflight failed. spirv-val --version did not run successfully.')
    exit 2
}

$skipped = [System.Collections.Generic.List[string]]::new()
$ignored = [System.Collections.Generic.List[string]]::new()
$originalRequireValidator = $env:STRATA_REQUIRE_SPIRV_VAL
try {
    $env:STRATA_REQUIRE_SPIRV_VAL = '1'
    & $cargo.Source test --workspace --locked -- --show-output 2>&1 | ForEach-Object {
        $line = $_.ToString()
        if ($line -match '^\s*SKIPPED(?:\s|:|$)' -or $line -match ': skipped\s*$') {
            $skipped.Add($line)
        } elseif ($line -match '^test .+ \.\.\. ignored(?:,.*)?\s*$') {
            $ignored.Add($line)
        }
        Write-Host $line
    }
    $status = $LASTEXITCODE
} finally {
    $env:STRATA_REQUIRE_SPIRV_VAL = $originalRequireValidator
}

Write-Host "Reported hardware or tool skips ($($skipped.Count))"
$skipped | ForEach-Object { Write-Host "  $_" }
Write-Host "Explicitly ignored tests ($($ignored.Count))"
$ignored | ForEach-Object { Write-Host "  $_" }
exit $status
