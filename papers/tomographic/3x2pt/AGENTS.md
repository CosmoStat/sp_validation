# AGENTS.md — Tomographic 3×2pt paper

Working rules for `papers/tomographic/3x2pt/`, the UNIONS tomographic 3×2pt analysis combining cosmic shear, galaxy–galaxy lensing, and galaxy clustering.

## Scope

- This directory holds the paper's analysis (`astra.yaml`) with its paper-specific figure scripts, tables, notebooks, and configuration.
- Reusable theory, likelihood, mock, covariance, and measurement code belongs in `src/sp_validation/` and shared workflows in `workflow/`; import from the package rather than duplicating logic here.
- Do not commit heavy outputs or PR validation artifacts; figure evidence for PRs belongs in PR descriptions (with figures hosted in gists).

## Blinding

- Any measurement or chain on real survey data must go through the repository's blinding path (`sp_validation.blinding`, `sacc_io.save(..., blind=...)`).
- Never print, paste, or commit a `.blind.json` file or report unblinded real-data cosmology.
- Validate end-to-end on mocks before running on blinded data.

## ASTRA spec

- `astra.yaml` here is the 3×2pt paper's analysis, declared by the repository's top-level `astra.yaml` as `cosmology_3x2pt`. Everything the paper turns into a plot or a number is an output of it, in sections ordered like the paper (data vector, mocks, covariance, validation, chains, figures).
- It has no outputs yet; they arrive with CosmoStat/sp_validation#502 and read the release from the catalogue paper's analysis by address (`catalog.redshifts.nz_tomo`, `catalog.data_vectors.data_vector_tomo`). Universes are in the top-level file.
- Validate from the repository root (`uvx --prerelease allow astra-tools@0.3.0rc5 validate --verify-evidence`).

## Conventions

- Read the repository root `CLAUDE.md` / `AGENTS.md` for container execution (`spv-container`), `ruff` formatting, and ASTRA/Lightcone conventions.
- Comments and docs describe what the code does now, not commit history.
