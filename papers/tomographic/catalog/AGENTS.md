# AGENTS.md — Tomographic catalogue paper (5000 deg²)

Working rules for `papers/tomographic/catalog/`, the UNIONS tomographic weak-lensing shear catalogue paper (5000 deg² footprint).

## Scope

- This directory holds the paper's analysis (`astra.yaml`) with its paper-specific figure scripts, tables, notebooks, and configuration.
- Reusable catalogue assembly, response/weight calibration, redshift calibration, PSF-systematics, and validation code belongs in `src/sp_validation/` and shared workflows in `workflow/` or `cosmo_val/`; import from the package rather than duplicating logic here.
- Do not commit heavy outputs or PR validation artifacts; figure evidence for PRs belongs in PR descriptions (with figures hosted in gists).

## Blinding

- Cosmological two-point measurements on real survey data must go through the repository's blinding path (`sp_validation.blinding`, `sacc_io.save(..., blind=...)`).
- Never print, paste, or commit a `.blind.json` file or unblind real-data signal.

## ASTRA spec

- `astra.yaml` here is the catalogue paper's analysis: everything from ShapePipe's run-1 catalogue to the release and its plots. The repository's top-level `astra.yaml` declares it as `catalog` and holds the ShapePipe pin, the shared decisions (fiducial cosmology, blinding) and the universes, which address this analysis's decisions as `catalog.<section>.<decision>`.
- Six sections under `analyses/`, in data order: `catalogue`, `shear_calibration`, `redshifts`, `footprint`, `psf_systematics`, `data_vectors`. A section reads this file as `paper` and the top-level file as `sp`.
- `data_vectors` holds the cosmic-shear data vectors and the cosmology-validation figures. Its recipes, and those of `psf_systematics`, call package entry points (`python -m sp_validation...`) directly inside Lightcone's container and share their implementations with the Snakemake workflow.
- Validate from the repository root (`uvx --prerelease allow astra-tools@0.3.0rc5 validate --verify-evidence`), and check `@sc [decision:...]` tags and `Values:` pins with `pytest src/sp_validation/tests/test_catalogue_match.py src/sp_validation/tests/test_nz_record.py src/sp_validation/tests/test_sample_record.py` inside the container.

## Conventions

- Read the repository root `CLAUDE.md` / `AGENTS.md` for container execution (`spv-container`), `ruff` formatting, and ASTRA/Lightcone conventions.
- Comments and docs describe what the code does now, not commit history.
