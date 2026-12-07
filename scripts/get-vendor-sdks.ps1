# On-demand vendor upscaler SDK & opt-in mod downloader/verifier
# (Authenticode publisher check + pinned SHA-256, Item 64 / 7.8).
param(
    [ValidateSet("verify", "get-fsr", "get-dlss", "get-xess", "get-mfg")]
    [string]$Action = "verify",
    [ValidateSet("fsr", "dlss", "xess", "mfg-unlocker")]
    [string]$Sdk = "fsr",
    [string]$DllPath = "",
    [string]$SourceUrl = "",
    [string]$DestDir = "",
    [string]$ExpectedSha256 = "",
    [switch]$OptIn,
    [switch]$RequireSignature
)

$ErrorActionPreference = "Stop"

$DefaultUrls = @{
    "get-fsr"  = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/latest"
    "get-dlss" = "https://github.com/NVIDIAGameWorks/Streamline/releases/latest"
    "get-xess" = "https://github.com/intel/xess/releases/latest"
    "get-mfg"  = "https://github.com/Nukem9/dlssg-to-fsr3/releases/latest"
}

$ExpectedSigners = @{
    "fsr"  = "Advanced Micro Devices"
    "dlss" = "NVIDIA Corporation"
    "xess" = "Intel Corporation"
}

function Test-ArtifactIntegrity {
    param(
        [string]$Label,
        [string]$FilePath,
        [string]$Sha256,
        [string]$SignerSubstring,
        [bool]$StrictSig
    )
    if (-not (Test-Path -LiteralPath $FilePath)) {
        throw "[$Label] Artifact not found: $FilePath"
    }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $FilePath).Hash.ToLowerInvariant()
    Write-Host "[$Label] SHA-256: $hash"

    if ($Sha256 -and ($hash -ne $Sha256.ToLowerInvariant())) {
        throw "[$Label] SHA-256 mismatch! Expected $Sha256, got $hash"
    }

    if ($SignerSubstring) {
        $sig = Get-AuthenticodeSignature -FilePath $FilePath
        if ($sig.Status -ne "Valid") {
            if ($StrictSig) {
                throw "[$Label] Authenticode signature invalid: $($sig.Status)"
            }
            Write-Warning "[$Label] Authenticode signature status: $($sig.Status)"
        } elseif ($sig.SignerCertificate.Subject -notlike "*$SignerSubstring*") {
            throw "[$Label] Unexpected Authenticode signer: $($sig.SignerCertificate.Subject) (expected *$SignerSubstring*)"
        } else {
            Write-Host "[$Label] Authenticode verified: $($sig.SignerCertificate.Subject)"
        }
    }
    return $hash
}

if ($Action -eq "verify") {
    if (-not $DllPath) {
        throw "verify action requires -DllPath"
    }
    $signer = if ($ExpectedSigners.ContainsKey($Sdk)) { $ExpectedSigners[$Sdk] } else { "" }
    Test-ArtifactIntegrity -Label $Sdk -FilePath $DllPath -Sha256 $ExpectedSha256 -SignerSubstring $signer -StrictSig:$RequireSignature | Out-Null
    exit 0
}

if ($Action -eq "get-mfg" -and -not $OptIn) {
    throw "MFG-Unlocker is an opt-in mod for RTX 20/30 DLSS Multi-Frame Generation. Re-run with -OptIn to proceed."
}

$url = if ($SourceUrl) { $SourceUrl } else { $DefaultUrls[$Action] }
$outDir = if ($DestDir) { $DestDir } else { Join-Path (Split-Path -Parent $PSScriptRoot) "target/vendor-sdks/$Action" }
[void][IO.Directory]::CreateDirectory($outDir)

$fileName = [IO.Path]::GetFileName(($url -split '\?')[0])
if (-not $fileName -or $fileName -eq "latest") {
    $fileName = "$Action-package.zip"
}
$destPath = Join-Path $outDir $fileName

Write-Host "[$Action] Downloading $url -> $destPath"
Invoke-WebRequest -Uri $url -OutFile $destPath -UseBasicParsing

$label = switch ($Action) {
    "get-fsr"  { "fsr" }
    "get-dlss" { "dlss" }
    "get-xess" { "xess" }
    "get-mfg"  { "mfg-unlocker" }
}
$signer = if ($Action -eq "get-fsr" -or $Action -eq "get-dlss" -or $Action -eq "get-xess") { $ExpectedSigners[$label] } else { "" }
$strict = ($Action -eq "get-fsr") -or $RequireSignature

$verifiedHash = Test-ArtifactIntegrity -Label $label -FilePath $destPath -Sha256 $ExpectedSha256 -SignerSubstring $signer -StrictSig:$strict
Write-Host "[$Action] Ready at $destPath (sha256=$verifiedHash)"
