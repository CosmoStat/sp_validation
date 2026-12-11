# 3×2pt paper

The analysis (`astra.yaml`), figures and tables of the UNIONS tomographic 3×2pt analysis, combining cosmic
shear, galaxy–galaxy lensing and galaxy clustering.

The scripts, config and notebooks only this paper needs live here, next to
this README. Code that other papers also need belongs in `src/sp_validation/`
and `workflow/`; see `papers/README.md` for the boundary.

## Forecast

`astra.yaml`'s outputs are the harmonic 3×2pt forecast of UNIONS v2 sources
with LSx lenses on the CLOE JAX likelihood (`sp_validation.cloe`): coverage
maps, theory spectra, bandpower windows with Gaussian and super-sample
covariance, the noiseless SACC, ten GLASS 3×2pt mocks, Fisher widths, three
chains and the table of constraints. `forecast.py` holds the steps (its
docstring lists them) and `config/unions_v2_lsx.yaml` the survey. The whole
set takes about an hour on 96 cores; the 3×2pt chain is ten minutes of it.

Decisions: the lens sample (`lens_sample`), coupled or decoupled bandpowers
(`bandpower_form`, coupled in the baseline) and the scale cut (`scale_cut`).
