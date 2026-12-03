# Supply-Chain Security & Release Verification

See [VERIFY.md](../VERIFY.md) in the repository root for full release verification and rollback commands.

## Quick Checklist
1. **Verify GitHub build provenance**:
   ```bash
   gh attestation verify strata-windows-x64.zip --repo HyperExtendedReality/strata
   ```
2. **Verify internal SHA-256 manifest**:
   ```powershell
   ./scripts/package-release.ps1 -Verify ./strata-windows-x64.zip
   ```
3. **Never run unsigned third-party DLLs** alongside `strata-cli.exe` unless verified against `THIRD_PARTY_NOTICES.md`.
