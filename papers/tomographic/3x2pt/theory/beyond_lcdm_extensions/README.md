# Beyond-$\Lambda$CDM Forecast Suite for UNIONS 2D 3×2pt + 3D Full-Shape

Wave 2 extension of `joint_3d_fullshape/` quantifying the constraining power of **UNIONS v2.0.0 2D 3×2pt + LSx v0.92 & high-$z$ `frostz` 3D full-shape ($P_0, P_2, P_4$)** on three flagship beyond-$\Lambda$CDM targets, with exact observable-level Planck 2018 CMB and DESI DR1/DR2 BAO priors and apples-to-apples comparisons against DES Y6-like, KiDS-Legacy-like, and DESI alone.

## Modules

- `mg_and_background.py` — Extended CAMB HMCode-2020 + PPF backend parameterized by primordial $\ln(10^{10} A_s)$ (tracking derived $S_8$, $r_d$, $r_*$, $100\theta_*$, $R$, $l_A$) with an exact DOP853 linear growth ODE solver for scale-independent modified gravity $\mu(a) = 1 + \mu_0 \Omega_{\rm DE}(a)/\Omega_{\rm DE,0}$ and $\Sigma(a) = 1 + \Sigma_0 \Omega_{\rm DE}(a)/\Omega_{\rm DE,0}$ normalized to GR CAMB at $\mu_0 = 0$.
- `external_priors.py` — Exact observable-level Fisher matrices for Planck 2018 primary CMB (TTTEEE+lowE compressed $(R, l_A, \omega_b, n_s, \ln 10^{10} A_s)$ + optional PR4 CMB lensing), DESI DR1 & DR2 BAO ($D_V/r_d, D_M/r_d, D_H/r_d$), DESI RSD $f\sigma_8(z)$ proxy, and matched-methodology DES Y6-like and KiDS-Legacy-like 2D 3×2pt benchmarks.
- `eg_gravity_test.py` — Direct bias-marginalized per-bin and combined $E_G(z) = \Omega_{m,0} \Sigma(z) / f(z)$ gravity test contrasting UNIONS 2D GGL ($\gamma_t$) against 3D RSD ($f\sigma_8$) across all 8 lens bins ($z \in [0.05, 1.15]$).
- `beyond_lcdm_fisher.py` — Unified 10-cosmology Fisher matrix engine, exact external-prior combination, derived $S_8$ Jacobian, and Modeller validation gate (theory-as-data $\chi^2 = 0$, ODE vs. CAMB GR check, half-step FD convergence, 200-mock LRT calibration, and `emcee` MCMC + exact nonlinear MG residual check).
- `run_beyond_lcdm.py` — Reproducible CLI running all forecasts, $\sigma_{\rm NMAD}$ sweeps, benchmarks, and validation.
- `plot_beyond_lcdm.py` — Generates $(w_0, w_a)$, $\sum m_\nu$, $(\mu_0, \Sigma_0)$, and $E_G(z)$ diagnostic figures.

## Reproducing

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=papers/tomographic/3x2pt/theory \
  python papers/tomographic/3x2pt/theory/beyond_lcdm_extensions/run_beyond_lcdm.py --out ./out_beyond_lcdm

python papers/tomographic/3x2pt/theory/beyond_lcdm_extensions/plot_beyond_lcdm.py \
  --results ./out_beyond_lcdm/results_beyond_lcdm.json --out ./out_beyond_lcdm/figs
```
