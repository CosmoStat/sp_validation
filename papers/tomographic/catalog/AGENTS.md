# AGENTS.md — Tomographic catalogue paper (5000 deg²)

Working rules for `papers/tomographic/catalog/`, the UNIONS tomographic weak-lensing shear catalogue paper (5000 deg² footprint).

## Scope

- Keep paper-specific figure scripts, tables, notebooks, and configuration here.
- Reusable catalogue assembly, response/weight calibration, redshift calibration, PSF-systematics, and validation code belongs in `src/sp_validation/` and shared workflows in `workflow/` or `cosmo_val/`; import from the package rather than duplicating logic here.
- Do not commit heavy outputs or PR validation artifacts; figure evidence for PRs belongs in PR descriptions (with figures hosted in gists).

## Blinding

- Cosmological two-point measurements on real survey data must go through the repository's blinding path (`sp_validation.blinding`, `sacc_io.save(..., blind=...)`).
- Never print, paste, or commit a `.blind.json` file or unblind real-data signal.

## ASTRA spec

- `papers/tomographic/catalog/astra.yaml` is the ASTRA 0.1 project root for the shared tomographic shear catalogue and release.
- It declares ShapePipe as a commit-pinned upstream (`analyses.shapepipe`), holds the shared fetches and universe `v2_0_0`, and organizes the upstream pipeline into five sub-analyses under `analyses/`: `catalogue`, `shear_calibration`, `redshifts`, `footprint`, and `psf_systematics`.
- Downstream tomographic papers (e.g. `papers/tomographic/3x2pt/`) own their own `astra.yaml` roots and import this root as a boundary.
- Validate spec edits with `astra validate --verify-evidence papers/tomographic/catalog/astra.yaml` (`astra-tools 0.3.0rc4`), and verify `@sc [decision:...]` tags and `Values:` pins with `pytest src/sp_validation/tests/test_catalogue_match.py src/sp_validation/tests/test_nz_record.py src/sp_validation/tests/test_sample_record.py` inside the container.

## Conventions

- Read the repository root `CLAUDE.md` / `AGENTS.md` for container execution (`spv-container`), `ruff` formatting, and ASTRA/Lightcone conventions.
- Comments and docs describe what the code does now, not commit history.
