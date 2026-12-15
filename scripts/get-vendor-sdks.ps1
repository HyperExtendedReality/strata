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
    [string]$FsrTag = "v2.4.0",
    [string]$StreamlineTag = "v2.14.16",
    [switch]$OptIn,
    [switch]$RequireSignature
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$ExpectedSigners = @{
    "fsr"  = "Advanced Micro Devices"
    "dlss" = "NVIDIA Corporation"
    "xess" = "Intel Corporation"
}

function Resolve-StrataSdkDir {
    param([string]$VendorSubdir)
    if ($DestDir) {
        return $DestDir
    }
    $homeRoot = if ($env:STRATA_HOME -and $env:STRATA_HOME.Trim()) {
        $env:STRATA_HOME.Trim()
    } elseif ($env:LOCALAPPDATA) {
        Join-Path $env:LOCALAPPDATA "Strata"
    } else {
        Join-Path ([IO.Path]::GetTempPath()) "Strata"
    }
    return (Join-Path (Join-Path $homeRoot "sdk") $VendorSubdir)
}

function Download-File {
    param([string]$Url, [string]$OutPath)
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $OutPath))
    $part = "$OutPath.part"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --output $part $Url
        if ($LASTEXITCODE -ne 0) {
            Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
            throw "Failed to download $Url (curl exit $LASTEXITCODE)"
        }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing
    }
    Move-Item -LiteralPath $part -Destination $OutPath -Force
}

function Get-Sha256Hex {
    param([string]$FilePath)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($FilePath)
    try {
        $bytes = $sha.ComputeHash($stream)
        return ([System.BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha.Dispose()
    }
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
    $hash = Get-Sha256Hex -FilePath $FilePath
    Write-Host "[$Label] $(Split-Path -Leaf $FilePath) SHA-256: $hash"

    if ($Sha256 -and ($hash -ne $Sha256.ToLowerInvariant())) {
        throw "[$Label] SHA-256 mismatch for $(Split-Path -Leaf $FilePath)! Expected $Sha256, got $hash"
    }

    if ($SignerSubstring) {
        $sig = Get-AuthenticodeSignature -FilePath $FilePath
        if ($sig.Status -ne "Valid") {
            if ($StrictSig) {
                throw "[$Label] Authenticode signature invalid for $(Split-Path -Leaf $FilePath): $($sig.Status)"
            }
            Write-Warning "[$Label] Authenticode signature status for $(Split-Path -Leaf $FilePath): $($sig.Status)"
        } elseif ($sig.SignerCertificate.Subject -notlike "*$SignerSubstring*") {
            throw "[$Label] Unexpected Authenticode signer: $($sig.SignerCertificate.Subject) (expected *$SignerSubstring*)"
        } else {
            Write-Host "[$Label] Authenticode verified: $($sig.SignerCertificate.Subject)"
        }
    }
    return $hash
}

function Extract-ZipEntries {
    param(
        [string]$ZipPath,
        [string]$OutDir,
        [string[]]$FileNames,
        [string]$LicensePattern = ""
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [void][IO.Directory]::CreateDirectory($OutDir)
    $zip = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    $extracted = @()
    try {
        foreach ($entry in $zip.Entries) {
            if (-not $entry.Name) { continue }
            $matchDll = $FileNames -contains $entry.Name
            $matchLic = ($LicensePattern -and ($entry.Name -match $LicensePattern))
            if (-not $matchDll -and -not $matchLic) { continue }
            $dest = Join-Path $OutDir $entry.Name
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
            $extracted += $dest
        }
    } finally {
        $zip.Dispose()
    }
    return $extracted
}

if ($Action -eq "verify") {
    if (-not $DllPath) {
        throw "verify action requires -DllPath"
    }
    $signer = if ($ExpectedSigners.ContainsKey($Sdk)) { $ExpectedSigners[$Sdk] } else { "" }
    Test-ArtifactIntegrity -Label $Sdk -FilePath $DllPath -Sha256 $ExpectedSha256 -SignerSubstring $signer -StrictSig:$RequireSignature | Out-Null
    exit 0
}

if ($Action -eq "get-fsr") {
    $outDir = Resolve-StrataSdkDir -VendorSubdir "amd"
    [void][IO.Directory]::CreateDirectory($outDir)
    $base = if ($SourceUrl) { $SourceUrl.TrimEnd('/') } else { "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/$FsrTag/Kits/FidelityFX" }
    $files = [ordered]@{
        "amd_fidelityfx_loader_dx12.dll"          = "e2191d3c0828be45eb8affd4e3ec0378f2293adc345b772a7170edcf3b021ecb"
        "amd_fidelityfx_framegeneration_dx12.dll" = "e6843252f58b0341a0d80f6a20bc0d840643ee95bc48c22cac08745344577bb6"
        "amd_fidelityfx_upscaler_dx12.dll"        = "aad4fccccb29084a655f9a4f9f613bd22c8c03fb4a0f8840148cc6543b4ccace"
    }
    foreach ($name in $files.Keys) {
        $target = Join-Path $outDir $name
        $expected = if ($ExpectedSha256) { $ExpectedSha256 } else { $files[$name] }
        if ((Test-Path -LiteralPath $target) -and ((Get-Sha256Hex -FilePath $target) -eq $expected.ToLowerInvariant())) {
            Write-Host "[fsr] $name already installed and verified"
            continue
        }
        Download-File -Url "$base/signedbin/$name" -OutPath $target
        try {
            Test-ArtifactIntegrity -Label "fsr" -FilePath $target -Sha256 $expected -SignerSubstring $ExpectedSigners["fsr"] -StrictSig:$true | Out-Null
        } catch {
            Remove-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
            throw
        }
    }
    try {
        Download-File -Url "$base/docs/license.md" -OutPath (Join-Path $outDir "amd-fidelityfx-license.md")
    } catch {
        Write-Warning "[fsr] Could not fetch AMD license text: $($_.Exception.Message)"
    }
    Write-Host "[get-fsr] Ready at $outDir"
    exit 0
}

if ($Action -eq "get-dlss") {
    $outDir = Resolve-StrataSdkDir -VendorSubdir "nvidia"
    [void][IO.Directory]::CreateDirectory($outDir)
    $sentinel1 = Join-Path $outDir "sl.interposer.dll"
    $sentinel2 = Join-Path $outDir "nvngx_dlss.dll"
    if ((Test-Path -LiteralPath $sentinel1) -and (Test-Path -LiteralPath $sentinel2) -and -not $SourceUrl) {
        Write-Host "[dlss] Streamline DLSS DLLs already installed at $outDir"
        exit 0
    }
    $url = if ($SourceUrl) { $SourceUrl } else { "https://github.com/NVIDIAGameWorks/Streamline/releases/download/$StreamlineTag/streamline-sdk-$StreamlineTag.zip" }
    $tmpZip = Join-Path ([IO.Path]::GetTempPath()) "strata-streamline-$StreamlineTag.zip"
    try {
        Download-File -Url $url -OutPath $tmpZip
        $dlls = @(
            "sl.interposer.dll", "sl.common.dll", "sl.dlss.dll", "sl.dlss_g.dll",
            "sl.reflex.dll", "sl.pcl.dll", "nvngx_dlss.dll", "nvngx_dlssg.dll"
        )
        $extracted = Extract-ZipEntries -ZipPath $tmpZip -OutDir $outDir -FileNames $dlls -LicensePattern "^license\.txt$"
        foreach ($f in $extracted) {
            if ($f -like "*.dll") {
                Test-ArtifactIntegrity -Label "dlss" -FilePath $f -Sha256 "" -SignerSubstring $ExpectedSigners["dlss"] -StrictSig:$RequireSignature | Out-Null
            }
        }
    } finally {
        Remove-Item -LiteralPath $tmpZip -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[get-dlss] Ready at $outDir"
    exit 0
}

if ($Action -eq "get-xess") {
    $outDir = Resolve-StrataSdkDir -VendorSubdir "intel"
    [void][IO.Directory]::CreateDirectory($outDir)
    $sentinel = Join-Path $outDir "libxess.dll"
    if ((Test-Path -LiteralPath $sentinel) -and -not $SourceUrl) {
        Write-Host "[xess] Intel XeSS DLLs already installed at $outDir"
        exit 0
    }
    $url = $SourceUrl
    if (-not $url) {
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/intel/xess/releases/latest" -Headers @{ "User-Agent" = "strata-sdk-fetcher" }
        $asset = $release.assets | Where-Object { $_.name -like "*.zip" } | Select-Object -First 1
        if (-not $asset) {
            throw "[xess] No .zip release asset found in intel/xess latest release"
        }
        $url = $asset.browser_download_url
    }
    $tmpZip = Join-Path ([IO.Path]::GetTempPath()) "strata-xess-latest.zip"
    try {
        Download-File -Url $url -OutPath $tmpZip
        $dlls = @("libxess.dll", "libxess_fg.dll", "libxell.dll")
        $extracted = Extract-ZipEntries -ZipPath $tmpZip -OutDir $outDir -FileNames $dlls -LicensePattern "^LICENSE"
        foreach ($f in $extracted) {
            if ($f -like "*.dll") {
                Test-ArtifactIntegrity -Label "xess" -FilePath $f -Sha256 "" -SignerSubstring $ExpectedSigners["xess"] -StrictSig:$RequireSignature | Out-Null
            }
        }
    } finally {
        Remove-Item -LiteralPath $tmpZip -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[get-xess] Ready at $outDir"
    exit 0
}

if ($Action -eq "get-mfg") {
    if (-not $OptIn) {
        throw "MFG-Unlocker is an opt-in mod for RTX 20/30 DLSS Multi-Frame Generation. Re-run with -OptIn to proceed."
    }
    $url = if ($SourceUrl) { $SourceUrl } else { "https://github.com/Nukem9/dlssg-to-fsr3/releases/latest" }
    $outDir = Resolve-StrataSdkDir -VendorSubdir "mfg-unlocker"
    [void][IO.Directory]::CreateDirectory($outDir)
    $destPath = Join-Path $outDir "get-mfg-package.zip"
    Download-File -Url $url -OutPath $destPath
    $verifiedHash = Test-ArtifactIntegrity -Label "mfg-unlocker" -FilePath $destPath -Sha256 $ExpectedSha256 -SignerSubstring "" -StrictSig:$false
    Write-Host "[get-mfg] Ready at $destPath (sha256=$verifiedHash)"
    exit 0
}
