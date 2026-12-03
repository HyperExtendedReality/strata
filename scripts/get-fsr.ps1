# Download and verify AMD FidelityFX SDK DLLs (Authenticode AMD signature + SHA-256, 7.8).
param(
    [string]$SourceUrl = "",
    [string]$DestDir = "",
    [string]$ExpectedSha256 = ""
)

& (Join-Path $PSScriptRoot "get-vendor-sdks.ps1") `
    -Action "get-fsr" `
    -Sdk "fsr" `
    -SourceUrl $SourceUrl `
    -DestDir $DestDir `
    -ExpectedSha256 $ExpectedSha256 `
    -RequireSignature
