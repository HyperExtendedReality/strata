# Opt-in MFG-Unlocker downloader for RTX 20/30 DLSS Multi-Frame Generation (SHA-256 verified, 7.8).
param(
    [switch]$OptIn,
    [string]$SourceUrl = "",
    [string]$DestDir = "",
    [string]$ExpectedSha256 = ""
)

& (Join-Path $PSScriptRoot "get-vendor-sdks.ps1") `
    -Action "get-mfg" `
    -Sdk "mfg-unlocker" `
    -SourceUrl $SourceUrl `
    -DestDir $DestDir `
    -ExpectedSha256 $ExpectedSha256 `
    -OptIn:$OptIn
