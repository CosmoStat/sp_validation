# AGENTS.md — Tomographic 3×2pt paper

Working rules for `papers/tomographic/3x2pt/`, the UNIONS tomographic 3×2pt analysis combining cosmic shear, galaxy–galaxy lensing, and galaxy clustering.

## Scope

- Keep paper-specific figure scripts, tables, notebooks, and configuration here.
- Reusable theory, likelihood, mock, covariance, and measurement code belongs in `src/sp_validation/` and shared workflows in `workflow/`; import from the package rather than duplicating logic here.
- Do not commit heavy outputs or PR validation artifacts; figure evidence for PRs belongs in PR descriptions (with figures hosted in gists).

## Blinding

- Any measurement or chain on real survey data must go through the repository's blinding path (`sp_validation.blinding`, `sacc_io.save(..., blind=...)`).
- Never print, paste, or commit a `.blind.json` file or report unblinded real-data cosmology.
- Validate end-to-end on mocks before running on blinded data.

## Conventions

- Read the repository root `CLAUDE.md` / `AGENTS.md` for container execution (`spv-container`), `ruff` formatting, and ASTRA/Lightcone conventions.
- Comments and docs describe what the code does now, not commit history.
