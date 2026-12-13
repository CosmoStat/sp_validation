# UNIONS 3×2pt Theory & Forecast Suite (Wave 1)

Unified, self-contained theory and forecasting suite for the UNIONS tomographic 3×2pt cosmology paper. Every study here operates strictly on synthetic / blinded theory data vectors (UNIONS v2.0.0 4-bin sources × LSx v0.92 and `frostz` DeepOpt lenses) using `pyccl` and `CAMB`.

## Executive Summary: Fiducial UNIONS 3×2pt Theory Choices

| Modeling Axis | Fiducial Baseline Choice | Robustness / Validation Gate | Headline Quantitative Finding |
|---|---|---|---|
| **Scale cuts & galaxy bias** | $R_{\min} = 6\,\text{Mpc}/h$ with 1-loop coevolution EFT bias ($b_1, b_2, b_{s^2}, b_{k^2}$) | Validate $R_{\min}=6\,\text{Mpc}/h$ on N-body/AbacusSummit mocks; linear bias is excluded even at $12\,\text{Mpc}/h$ | Linear bias fails the $0.3\sigma$ gate even at $12\,\text{Mpc}/h$ ($-1.5\sigma$); 1-loop coev EFT + `HMCode2020` gives $-0.07\sigma$ nonlinear MAP $S_8$ bias on `BAHAMAS 8.0` ($\sigma(S_8)=0.0153$ LSx / $0.0117$ `frostz`) |
| **Baryonic feedback** | Free `HMCode2020` $\log_{10} T_{\rm AGN}$ (with $\theta_{\min}^+ = 2.5'$, $\theta_{\min}^- = 25'$) | 2-mode baryonic PCA robustness check (or external X-ray/kSZ prior on PC2) | Out-of-family strong feedback (`FLAMINGO` $f_{\rm gas}-8\sigma$) biases `HMCode2020` by $-1.20\sigma$ (MAP) via cosmic shear; 2-mode PCA keeps bias $<0.25\sigma$ everywhere at $\sim 70\%$ $\sigma(S_8)$ penalty without external priors |
| **Intrinsic Alignments (IA)** | NLA-z / TATT baseline + external LSx direct IA priors | Source size-split internal diagnostic + flexible per-bin / blue-red IA model (Wave 2) | True TATT biases NLA by $>1.4\sigma$ in $S_8$; a realistic UNIONS blue-source size zero-crossing induces a stealth $0.9\text{–}1.4\sigma$ $S_8$ bias invisible to power-law NLA-z/TATT, detectable internally at $\sim 8.5\sigma$ via size-splitting. Adding high-$z$ `frostz` lenses + overlapping pairs self-calibrates per-bin linear IA at only $3\%$ $S_8$ penalty; LSx direct IA priors recover $\sim 80\%$ of the TATT penalty |
| **Non-Limber, RSD & magnification** | Exact non-Limber + RSD (`pyccl` FKEM / `CAMB`) and measured flux-perturbed $\alpha_{\rm mag}$ | Mandatory for all baseline $C_\ell^{gg}$ and $C_\ell^{g\kappa}$ predictions | Omitting exact non-Limber + RSD biases $\Omega_m$ by $1.2\text{–}1.7\sigma$ ($0.4\text{–}0.7\sigma$ in 5-param $\Lambda$CDM). Omitting/mis-specifying magnification biases $S_8$ by $0.26\text{–}0.99\sigma$ on `frostz` ($0.75\sigma$ in $\Omega_m$ on LSx). Existing $\alpha_{\rm mag}$ calibrations pass the $<0.15\sigma$ $S_8$ budget (LSx by $>100\times$; `frostz` at $0.06\text{–}0.10\sigma$) |
| **Lens tomography & photo-$z$ nuisances** | Combined `LSx + frostz DeepOpt` (6–8 lens bins, auto + cross-bin $w_{gg}$) with shift + stretch $(\Delta z_i, s_i)$ | Verified by 32/32 converged nonlinear MAP fits against non-Gaussian tail/outlier stress tests | Adding `frostz` in 6–8 bins boosts $(\Omega_m, S_8)$ FoM by $34\text{–}55\%$ over LSx-only and cuts high-$z$ source photo-$z$ and IA errors by $\sim 35\%$; cross-bin clustering shrinks lens $\Delta z$ errors by $48\text{–}64\%$. Shift+stretch keeps $S_8$ bias $<0.17\sigma$ at $<0.3\%$ error inflation (shift-only fails at $-0.29\sigma$) |
| **Covariance & point-mass (PM)** | Curved-sky iNKA Gaussian on the true patchy mask + halo-model SSC + 1-halo cNG; exact analytic PM marginalization in $\gamma_t(\theta)$ | Hybrid shrinkage if mock covariances are used ($<0.8\%$ noise at $N_{\rm mocks}=200$ vs $>4{,}000$ for pure mocks) | Patchy-mask curved-sky mode-coupling dominates (naive $f_{\rm sky}$ inflates post-fit $\chi^2$ by $+30\%$ and underestimates $\sigma(\Omega_m)$ by $6.7\%$). Non-Gaussian terms widen $\sigma(S_8)$ by $+4.9\%$ ($+3.7\%$ SSC, $+1.3\%$ cNG) with negligible $\chi^2$ shift. Analytic PM marginalization at $R_{\min}=4\text{–}6\,\text{Mpc}/h$ eliminates $>98\%$ of 1-halo/baryonic $\gamma_t$ bias ($\le 0.03\sigma$) at essentially zero equal-safety $S_8$ penalty |
| **Joint 2D 3×2pt + 3D full-shape** | Exact mode-separated joint 2D 3×2pt + 3D full-shape (`LSx` + high-$z$ `frostz` $\sigma_{\rm NMAD} \lesssim 0.01$) | Zero double-counting of transverse lens modes | Breaks the lensing $(\Omega_m, S_8)$ degeneracy nearly orthogonally: boosts $\Lambda$CDM FoM by $2.8\times$ and $(w_0, w_a)$ FoM by $3.7\times$ at $\sigma_{\rm NMAD}=0.01$. Tightening $\sigma_{\rm NMAD}$ toward $0.005\text{–}0.008$ yields much larger gains than higher number density or outlier rates below $2\%$ |

## Directory Layout

```text
papers/tomographic/3x2pt/theory/
├── README.md                              # This executive summary
├── data/nz/                               # Forecast n(z) tables (UNIONS v2 4-bin sources, LSx v0.92 5-bin lenses)
├── results/                               # Distilled Wave 1 JSON summary tables
│   ├── ia_misspecification_matrix.json
│   ├── ia_self_calibration.json
│   ├── photoz_nuisance_stress_test.json
│   └── tomography_design_summary.json
├── covariance_budget/                     # 1. Covariance (G+SSC+cNG), patchy-mask iNKA, hybrid shrinkage & PM marginalization
│   ├── README.md
│   ├── unions_setup.py
│   ├── masks_and_coupling.py
│   ├── cov_budget_harmonic.py
│   ├── mock_noise_and_hybrid.py
│   └── point_mass_marginalization.py
├── joint_3d_fullshape/                    # 2. Joint 2D 3x2pt + 3D full-shape (LSx + high-z frostz) forecast suite
│   ├── README.md
│   ├── config.py
│   ├── cosmology_backend.py
│   ├── model_2d_3x2pt.py
│   ├── model_3d_fullshape.py
│   ├── fisher_and_likelihood.py
│   ├── run_all_forecasts.py
│   └── plot_figures.py
├── ia_3x2pt_engine.py                     # 3. 1-loop TATT & red/blue IA engine
├── run_ia_misspecification.py             #    IA misspecification matrix runner
├── run_ia_self_calibration.py             #    IA self-calibration & size-split runner
├── nonlimber_rsd_mag_lib.py               # 4. Exact non-Limber (FKEM/CAMB), RSD & magnification library
├── audit_nonlimber_rsd_mag.py             #    Full non-Limber / RSD / magnification bias audit
├── test_nonlimber_rsd_mag.py              #    Unit & numerical verification tests for non-Limber / RSD / mag
├── photoz_tomo_core.py                    # 5. Core 3x2pt + cross-bin clustering engine for photo-z & tomography
├── tomography_design_study.py             #    Lens tomographic binning comparison (LSx vs LSx+DeepOpt/high-z)
├── photoz_nuisance_stress_test.py         #    Shift vs shift+stretch vs outlier/PCA photo-z stress tests + MAP
├── scale_cuts_baryons.py                  # 6. 1-loop EFT bias & baryonic feedback (HMCode/BAHAMAS/FLAMINGO/BCM/PCA)
├── plot_scale_cuts_baryons.py             #    Diagnostic figure generator for scale cuts & baryons
└── test_theory_smoke.py                   # Unified smoke & invariant test suite covering all 6 Wave 1 modules
```

## Running Tests

From the repository root (or inside the `sp_validation` environment with `pyccl`, `camb`, `scipy`, `numpy`, `pyyaml`, `pytest`):

```bash
pytest papers/tomographic/3x2pt/theory/test_theory_smoke.py papers/tomographic/3x2pt/theory/test_nonlimber_rsd_mag.py -o addopts=""
```
