# UNIONS Synthetic-Data Toolbox

Four composable rungs of synthetic data sharing the single-source-of-truth
cosmology in `sp_validation.theory` (`config/analysis_cosmology.json` by
default; pass `--cosmology <path>` to switch every rung at once) and one
UNIONS tomographic SACC output contract.

| Rung | Generator | Source placement / noise | What it answers | What it drops |
|---|---|---|---|---|
| **1. Noiseless theory vector** | `mocks.noiseless.build_noiseless_sacc` | Analytic theory (`sp_validation.theory` + exact windows & COSEBIs operator) | Likelihood input handling, ordering, bandpower windows, parameter recovery | Shape noise, cosmic variance, source clustering, reduced shear, non-Gaussian covariance, PSF leakage |
| **2. Unconstrained lightcone mocks** | `mocks.toolbox.generate_catalogue(source_placement="mock", shape_noise="drawn"\|"none")` | `fwdmodel` total-matter (`delta_tot`) lightcone + mock-sampled sources per shell, uniform weights `w=1` | Known-truth recovery through the full measurement pipeline; independent-universe scatter | Real sub-pixel footprint, real weight distribution, empirical `\|e\|` distribution, exact N-body non-Gaussian covariance |
| **3. Catalogue twin** | `mocks.toolbox.generate_catalogue(source_placement="data", shape_noise="rotated"\|"drawn"\|"none")` | Real v2.0.0 `(RA, Dec, w_des, TOM_BIN_ID)`, bin-grouped `fwdmodel.catalog.paint_sources` (`block_size=None`), per-bin `response_path` recalibration, and `fwdmodel.catalog.inject_systematics` `(alpha_b, beta_b)` | Pipeline tested on the real survey's galaxies, weights, mask, shape-noise floor, and PSF leakage | Source clustering (`<delta_s gamma>`), reduced shear (when `shear="gamma"`), exact N-body non-Gaussian covariance, PSF leakage (when `alpha=beta=0`) |
| **4a. Constrained realizations (external field)** | `mocks.constrained.solve_external_conditioning` (`fwdmodel.condition.condition_hr`) | Hoffman–Ribak conditioned on an external field `kappa_ext` (e.g. CMB lensing) | Cross-covariance and reconstruction response for UNIONS × ACT/SPT | Unphysical bispectrum if lognormal-conditioned (quantifiable against `shell_transform="gaussian"`) |
| **4b. Constrained realizations (real sky)** | `mocks.constrained.solve_realsky_conditioning` (`fwdmodel.condition.condition_hr`) | Wiener-filtered posterior draws conditioned on a noisy observed sky `d = T delta + n` | Conditional systematics checks sharing real large-scale structure | **Unconditional cosmic variance**: posterior variance is `(1 - W_ell) S_ell < S_ell`; do not use for unconditional survey covariance |

## Quick CLI usage

```bash
# Rung 1: noiseless tomographic theory SACC (chi2 == 0 on read-back)
python scripts/glass_mock/synthetic_toolbox.py noiseless \
  --template data/v2.x/v2.0.0/data_vector/SP_v2.0_tomo.sacc \
  --output out/rung1_analysis_cosmo.sacc --verify

# Rung 2: unconstrained GLASS mock-sampled catalogue
python scripts/glass_mock/synthetic_toolbox.py catalogue \
  --source-placement mock --shape-noise drawn --seed 1 \
  --nz data/v2.x/v2.0.0/nz/nz_tomo.txt \
  --mask data/v2.x/v2.0.0/masks/footprint-tomo-nside4096-ring.fits \
  --n-arcmin2 0.825 0.866 0.942 1.446 \
  --sigma-e 0.265 0.262 0.273 0.277 \
  --cache out/cache --output out/rung2_seed1.h5

# Rung 3: catalogue twin painted onto real v2.0.0 galaxies (with per-bin R_k recalibration
# and optional per-bin alpha_b / beta_b PSF-leakage injection)
python scripts/glass_mock/synthetic_toolbox.py catalogue \
  --source-placement data --shape-noise rotated --seed 1 \
  --nz data/v2.x/v2.0.0/nz/nz_tomo.txt \
  --input-catalogue data/v2.x/v2.0.0/catalogs/calibrated \
  --response-path data/v2.x/v2.0.0/catalogs/response.json \
  --alpha 0.051 0.015 0.003 0.034 \
  --beta 1.32 1.03 1.45 1.37 \
  --psf-residual-map out/star_de_map.npz \
  --maps out/sky_seed1 --cache out/cache --output out/rung3_seed1.h5

# Measure any synthetic catalogue into UNIONS tomographic SACC
python scripts/glass_mock/synthetic_toolbox.py measure \
  --catalogue out/rung3_seed1.h5 \
  --nz data/v2.x/v2.0.0/nz/nz_tomo.txt \
  --template-sacc data/v2.x/v2.0.0/data_vector/SP_v2.0_tomo.sacc \
  --output out/rung3_seed1.sacc
```
