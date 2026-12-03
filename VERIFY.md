# Verifying and switching portable releases

The Portable release packages workflow builds Windows and Linux archives. Each archive includes a checksum manifest for its payload and an external SHA-256 file for the archive itself. When the workflow runs with attestations enabled, verify the archive's signed provenance before installation.

```bash
gh attestation verify strata-windows-x64.zip --repo HyperExtendedReality/strata
```

Check the internal manifest with PowerShell 7. The verifier rejects duplicate entries, invalid paths, missing files and payloads without checksums.

```powershell
./scripts/package-release.ps1 -Verify ./strata-windows-x64.zip
```

After extracting a verified archive, `sha256sum -c SHA256SUMS.txt` also checks the listed files from the extracted root.

## Install and roll back

Use an expected archive checksum obtained from the attested artifact or an independently trusted source. The release manager keeps each complete runner in its own version directory and updates the current selection only after verification and extraction finish.

```powershell
./scripts/package-release.ps1 -Install ./strata-windows-x64.zip -ExpectedSha256 $expected -InstallRoot ./portable
./scripts/package-release.ps1 -Current -InstallRoot ./portable
./scripts/package-release.ps1 -Rollback -InstallRoot ./portable
```

These commands return the selected `releaseRoot`. Start the launcher or native runner from that folder. An interrupted extraction leaves the previous selection active. Run the install again to stage a fresh copy. Keep game data and shader caches outside the managed release directory. Point successive launchers at the same data paths.
