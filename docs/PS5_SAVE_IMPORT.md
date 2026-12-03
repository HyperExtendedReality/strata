# PS5 Save Import Guide

Strata's launcher includes a built-in **PS5 Save Importer** (`Import PS5 Save`) and generic **Export/Import Save** actions.

## Supported Input
- Decrypted PS5 save folders exported from your own console (containing the title's `.sav` / payload files).
- System metadata inside `sce_sys/` is automatically skipped during import so only game payload files are copied into Strata's save directory.

## How to Import
1. Open the Strata Launcher and navigate to the **Saves** tab.
2. Click **Import PS5 Save** and select the decrypted save folder.
3. Strata copies the payload files into `%LOCALAPPDATA%\Strata\saves` (or your configured `--data-root`).
4. Before overwriting an existing save, use `scripts/save-profiles.ps1 -Action backup -ProfileName pre-import` to create a named backup.
