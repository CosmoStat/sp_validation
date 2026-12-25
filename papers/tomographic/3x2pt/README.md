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
covariance, the noiseless SACC, ten narcissus 3×2pt mocks, Fisher widths, three
chains and the table of constraints. `sp_validation.pipeline_3x2pt` holds the steps (its
docstring lists them) and `config/unions_v2_lsx.yaml` the survey. The whole
set takes about an hour on 96 cores; the 3×2pt chain is ten minutes of it.

Decisions: the lens sample (`lens_sample`), coupled or decoupled bandpowers
(`bandpower_form`, coupled in the baseline) and the scale cut (`scale_cut`).

## Mocks

One narcissus sky per seed (`sp_validation.mocks.threextwopt`: lognormal matter
shells combined into every lens density and source convergence, kept as
harmonic coefficients) is sampled two ways. The **map mocks** (`glass_mocks`)
put it on the forecast's coverage maps with Poisson counts and Gaussian shape
noise and measure it with the forecast's estimator: cheap, for checking the
forecast and its chains. The **catalogue mocks** (`mock_vector`,
`mock_ensemble`) are digital twins of the data: shear painted on the
release's galaxies with their weights, bins and shape noise, lenses drawn by
thinning inside the lens mask, measured by the estimator that will measure the
data (`sp_validation.measure_3x2pt`). The catalogue mocks' sources sit at real
positions, so they carry no clustering of sources with lenses (no boost factor,
no source magnification), and every field is band-limited at ℓ = 2600.

## Null tests

`nulls.json` of each run (`sp_validation.null_tests_3x2pt`, whose docstring
lists the tests) gives every realisation a p-value per test: its rank among drawn skies
measured by the same code. Mocks rank among themselves; data name a mock run as
`nulls.reference`. Nothing is compared with zero, because masks alone put power in
BB. Stars, survey-property maps and a table of source properties, named under
`nulls`, add the tests that need them. Halves of the sources in signal to noise,
magnitude, or size are diagnostics and not ranked (brightness splits are withheld while
blinded because uncalibrated aperture fading in fixed color cells retains ~10% of the
lensing signal; size splits measure real intrinsic-alignment differences). The statistics leave the measurement
unblinded, since they hold no signal; the shear ratios are taken before the
blind, which would move them.

## Directory layout

| Directory | Contents |
|---|---|
| `blinded_validation/` | UNIONS v2.0.0 3×2pt validation scripts with their own blinding layer (`blinding.py`), for LSx and `frostz` DeepOpt lenses: theory & covariance (`theory_3x2pt.py`, `stage_v_and_cov.py`), 24 DES/KiDS/HSC-grade null & internal-consistency tests (`stage_sd_null_tests.py`, `measure_d6_splits.py`), blinded chains (`stage_p_blinded_chains.py`), cross-probe covariance and multi-band `w_sys` systematics closures (`wave3_*.py`, `wave4_*.py`), and figure scripts. |
| `lens_sample/` | `frostz` DeepOpt lens sample selection & reconnaissance (`frostz_lens_recon.py`), clustering-$z$ / photo-$z$ $n(z)$ calibration (`lens_nz_calibration.py`), and 1-loop EFTofLSS nonlinear-bias validation and JAX benchmarks (`eft_mock_validation.py`, `jax_nlbias.py`, `benchmark_eft.py`, `eft_architecture_memo.md`). |
| `magnification/` | LSx v0.92 lens magnification slopes (`lsx_bin_slopes.py`, `lsx_full_response.py`, `lsx_type_response.py`, `lsx_zsel_response.py`), UNIONS v2.0.0 source magnification count response (`unions_size_response.py`), and 3×2pt magnification bias & Fisher impact (`forecast_mag.py`, `unions_v2_lsx.yaml`, lightweight JSON summaries in `results/` and `results_nz/`). |
| `lsx3d/` | 3D / multi-slice LSx clustering + 3×2pt Fisher and MCMC (`fisher3d.py`, `sample3d.py`), non-Limber & Kaiser RSD corrections (`rsd_correction.py`), 1-loop nonlinear truth tests (`nl_truth.py`, `nl_truth2.py`), and plotting scripts. |
| `ladder/` | Realism ladder rung 1 (`prior_ladder.py`): prior and scale-cut sensitivity sweeps on the CLOE JAX 3×2pt forecast products. |
| `fisher_forecast/` | Config-driven UNIONS × SPHEREx 4,900 deg² 3×2pt Fisher forecast (`src/`, `scripts/`, `configs/`), covering harmonic and real-space probes and systematic-error budgets. |
| `inputs/` | Lightweight LSx v0.92 lens metadata (`lens_bins.json`, `wtheta_fit.json`, `RESULT.md`) and UNIONS v2.0.0 source mean-$z$ error covariance (`nz_mean_errors.json`). Binary `.npz` / `.fits` / `.parquet` data products stay on the cluster, not in git. |

## Blinding

The pipeline conceals a real vector before it is written, under the blind its run declares ([workflow/README.md](../../../workflow/README.md), Blinding). The scripts in `blinded_validation/` blind with their own `blinding.py`, not with the repository's. Secret blind seeds (`.blind.json`, `.blind_secret.json`) and unblinded real-data cosmology outputs are never committed.
