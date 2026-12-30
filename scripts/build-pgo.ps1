param(
    [switch]$Instrument,
    [switch]$Merge,
    [switch]$Build,
    [string]$ProfDir = "target/pgo-data",
    [string]$ProfData = "target/pgo-data/merged.profdata",
    [string]$TargetDir = "target"
)

$ErrorActionPreference = "Stop"

if (-not ($Instrument -or $Merge -or $Build)) {
    Write-Host "Usage: .\scripts\build-pgo.ps1 [-Instrument | -Merge | -Build] [-ProfDir <dir>] [-ProfData <file>]"
    exit 1
}

if ($Instrument) {
    New-Item -ItemType Directory -Force -Path $ProfDir | Out-Null
    $absProf = (Resolve-Path $ProfDir).Path
    $env:RUSTFLAGS = "-Cprofile-generate=$absProf"
    Write-Host "[PGO] Building instrumented strata-cli (profile: release-fat, profdir: $absProf)"
    cargo build --profile release-fat -p strata-cli --target-dir $TargetDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "[PGO] Run the instrumented binary through representative gameplay, then invoke -Merge."
}

if ($Merge) {
    $llvmProfdata = Get-Command llvm-profdata -ErrorAction SilentlyContinue
    if (-not $llvmProfdata) {
        $rustcSysroot = (rustc --print sysroot).Trim()
        $candidate = Join-Path $rustcSysroot "lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-profdata.exe"
        if (Test-Path $candidate) {
            $llvmProfdata = $candidate
        } else {
            throw "llvm-profdata not found. Install via: rustup component add llvm-tools"
        }
    }
    $outParent = Split-Path -Parent $ProfData
    if ($outParent) { New-Item -ItemType Directory -Force -Path $outParent | Out-Null }
    Write-Host "[PGO] Merging raw profiles from $ProfDir -> $ProfData"
    & $llvmProfdata merge -o $ProfData $ProfDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Build) {
    if (-not (Test-Path $ProfData)) {
        throw "Merged profile not found at $ProfData. Run -Merge first."
    }
    $absData = (Resolve-Path $ProfData).Path
    $env:RUSTFLAGS = "-Cprofile-use=$absData -Cllvm-args=-pgo-warn-missing-function"
    Write-Host "[PGO] Building optimized strata-cli (profile: release-fat, profdata: $absData)"
    cargo build --profile release-fat -p strata-cli --target-dir $TargetDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "[PGO] Done: $TargetDir\release-fat\strata-cli.exe"
}
