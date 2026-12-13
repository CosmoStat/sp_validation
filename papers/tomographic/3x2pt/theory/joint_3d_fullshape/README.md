# Joint UNIONS 2D 3×2pt + 3D Full-Shape (LSx + high-$z$ `frostz`) Forecast

Unified Fisher and synthetic-likelihood forecast quantifying the cosmological and degeneracy-breaking gain of combining **UNIONS v2.0.0 2D 3×2pt** ($C_\ell^{\kappa\kappa}, C_\ell^{g\kappa}, C_\ell^{gg}$) with **3D full-shape galaxy clustering** ($P_0(k), P_2(k), P_4(k)$) from **LSx v0.92** ($z \in [0.05, 0.55]$) plus a **high-$z$ `frostz` sample** ($z \in [0.55, 1.15+]$, $\sigma_{\rm NMAD} \sim 0.01$).

## Modules

- `config.py` — Fiducial cosmology (`analysis_cosmology.json`), UNIONS v2.0.0 source bins, LSx v0.92 lens bins (`lens_bins.json`), configurable high-$z$ `frostz` bins, scale cuts, and priors.
- `cosmology_backend.py` — CAMB HMCode-2020 backend with PPF $(w_0, w_a)$ dark energy, massive neutrinos ($\sum m_\nu$, separate $P_{cb}$ and $P_{mm}$), $f_{cb}(z)$, and vectorized 1-loop Eulerian PT bias kernels ($P_{b_1 b_2}, P_{b_1 b_{s^2}}, P_{b_2^2}, P_{b_2 b_{s^2}}, P_{b_{s^2}^2}$).
- `model_2d_3x2pt.py` — 2D Limber 3×2pt spectra with shared $(b_1, b_2, b_{s^2})$, NLA intrinsic alignments, magnification bias, shear/photo-$z$ nuisances, exact Knox multi-probe covariance, and `include_2d_gg=False` mode for zero-double-counting combination with 3D $P_\ell(k)$.
- `model_3d_fullshape.py` — 3D redshift-space multipoles $P_0, P_2, P_4$ with shared $(b_1, b_2, b_{s^2})$, Kaiser RSD, EFT counterterms $(c_0, c_2, c_4)$, Alcock–Paczynski distortion, exact radial photo-$z$ smearing $\exp(-(k_\parallel \sigma_\chi)^2)$, outlier dilution $(1 - f_{\rm out})^2$, and Grieb+2016 Gaussian multipole covariance.
- `fisher_and_likelihood.py` — Shared-cosmology-bank Fisher matrix engine, model slicing ($\Lambda$CDM, $w_0 w_a$CDM, $\Lambda$CDM+$\sum m_\nu$), and synthetic-likelihood verification (theory-as-data $\chi^2 = 0$, 200-mock LRT calibration, `emcee` MCMC check).
- `run_all_forecasts.py` — Reproducible CLI running probe comparisons, $(\sigma_{\rm NMAD}, f_{\rm out})$ sensitivity grid, high-$z$ `frostz` sweet-spot optimization, and validation.
- `plot_figures.py` — Generates forecast contours, photo-$z$/outlier sensitivity panels, and high-$z$ sweet-spot heatmaps.

## Reproducing

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=papers/tomographic/3x2pt/theory \
  python papers/tomographic/3x2pt/theory/joint_3d_fullshape/run_all_forecasts.py --out ./out

python papers/tomographic/3x2pt/theory/joint_3d_fullshape/plot_figures.py \
  --results ./out/results_joint_3d_fullshape.json --out ./out/figs
```
