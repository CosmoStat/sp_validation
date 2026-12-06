# AGENTS.md — Tomographic catalogue paper (5000 deg²)

Working rules for `papers/tomographic/catalog/`, the UNIONS tomographic weak-lensing shear catalogue paper (5000 deg² footprint).

## Scope

- Keep paper-specific figure scripts, tables, notebooks, and configuration here.
- Reusable catalogue assembly, response/weight calibration, redshift calibration, PSF-systematics, and validation code belongs in `src/sp_validation/` and shared workflows in `workflow/` or `cosmo_val/`; import from the package rather than duplicating logic here.
- Do not commit heavy outputs or PR validation artifacts; figure evidence for PRs belongs in PR descriptions (with figures hosted in gists).

## Blinding

- Cosmological two-point measurements on real survey data must go through the repository's blinding path (`sp_validation.blinding`, `sacc_io.save(..., blind=...)`).
- Never print, paste, or commit a `.blind.json` file or unblind real-data signal.

## Conventions

- Read the repository root `CLAUDE.md` / `AGENTS.md` for container execution (`spv-container`), `ruff` formatting, and ASTRA/Lightcone conventions.
- Comments and docs describe what the code does now, not commit history.
