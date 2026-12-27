# 3×2pt paper

The analysis (`astra.yaml`), figures and tables of the UNIONS tomographic 3×2pt analysis, combining cosmic
shear, galaxy–galaxy lensing and galaxy clustering.

The scripts, config and notebooks only this paper needs live here, next to
this README. Code that other papers also need belongs in `src/sp_validation/`
and `workflow/`; see `papers/README.md` for the boundary.

## Directory layout

| Directory | Contents |
|---|---|
| `inputs/` | LSx v0.92 lens metadata (`lens_bins.json`, `wtheta_fit.json`, `RESULT.md`) and the errors of the UNIONS v2.0.0 source mean redshifts (`nz_mean_errors.json`). |
| `magnification/` | Magnification slopes and selection responses of the LSx v0.92 lenses (`lsx_bin_slopes.py`, `lsx_full_response.py`, `lsx_type_response.py`, `lsx_zsel_response.py`), the lens n(z) (`lsx_lens_nz.py`), and the count response of the UNIONS v2.0.0 sources (`unions_size_response.py`), each beside its JSON result. |
| `lens_sample/` | The `frostz` lens sample: selection (`frostz_lens_recon.py`) and n(z) calibration from clustering and photometric redshifts (`lens_nz_calibration.py`). |
| `lsx3d/` | LSx clustering in thin redshift slices combined with the 3×2pt: Fisher (`fisher3d.py`), chains (`sample3d.py`), non-Limber and redshift-space corrections (`rsd_correction.py`), nonlinear tests and figures. `fisher3d.py`, which also starts the chains, needs porting from `sp_validation.cloe.vector`, a module that no longer exists, to `sp_validation.cloe.probe`. |
| `ladder/` | Sensitivity of the forecast to priors and scale cuts (`prior_ladder.py`); it needs `sp_validation.cloe.survey`. |

Catalogues, chains and other binary products stay on the clusters. The `.sbatch` files carry the paths of Calum Murray's runs on Nibi.

## Shared machinery

Theory, covariance, likelihood and blinding come from `src/sp_validation/`, not from this folder. A measurement on
real data is concealed by `sp_validation.blinding` as it is written (`sacc_io.save(..., blind=...)`), under the one
UNIONS blind. Blind records (`*.blind.json`) and unblinded cosmology are never committed.
