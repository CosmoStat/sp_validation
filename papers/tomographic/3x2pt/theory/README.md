# UNIONS 3×2pt Theory & Forecast Suite (Wave 1 + Wave 2)

Unified, self-contained theory, forecasting, and blinding verification suite for the UNIONS tomographic 3×2pt cosmology paper. Every study here operates strictly on synthetic / blinded theory data vectors (UNIONS v2.0.0 4-bin sources × LSx v0.92 and `frostz` DeepOpt lenses) using `pyccl` and `CAMB`.

## Executive Summary: Fiducial UNIONS 3×2pt Theory Decisions

> **Audit status:** All **Wave 1** items have completed internal review/tempering. The five **Wave 2** suites (blue-IA mitigation, 5×2pt/6×2pt CMB lensing, beyond-ΛCDM/MG/$E_G$, pre-unblinding & Muir blinding protocol, and cluster + $w_{cg}$ forecast) are integrated below and **awaiting independent fresh-context audit** (`wave2-fresh-context-theory-audit`) prior to final tempering.

### Wave 1 — Core 3×2pt Baseline Theory & Forecast Decisions (Tempered)

| Modeling Axis | Fiducial Baseline Choice | Robustness / Validation Gate | Headline Quantitative Finding | Audit Status |
|---|---|---|---|---|
| **Scale cuts & galaxy bias** | $R_{\min} = 6\,\text{Mpc}/h$ with 1-loop coevolution EFT bias ($b_1, b_2, b_{s^2}, b_{k^2}$) | Validate $R_{\min}=6\,\text{Mpc}/h$ on N-body/AbacusSummit mocks; linear bias excluded even at $12\,\text{Mpc}/h$ | Linear bias fails the $0.3\sigma$ gate even at $12\,\text{Mpc}/h$ ($-1.5\sigma$); 1-loop coev EFT + `HMCode2020` gives $-0.07\sigma$ nonlinear MAP $S_8$ bias on `BAHAMAS 8.0` ($\sigma(S_8)=0.0153$ LSx / $0.0117$ `frostz`) | Tempered (Wave 1) |
| **Baryonic feedback** | Free `HMCode2020` $\log_{10} T_{\rm AGN}$ ($\theta_{\min}^+ = 2.5'$, $\theta_{\min}^- = 25'$) | 2-mode baryonic PCA robustness check (or 6×2pt / X-ray / kSZ prior on PC2) | Out-of-family strong feedback (`FLAMINGO` $f_{\rm gas}-8\sigma$) biases `HMCode2020` by $-1.20\sigma$ (MAP) via cosmic shear; 2-mode PCA keeps bias $<0.25\sigma$ everywhere at $\sim 70\%$ $\sigma(S_8)$ penalty in 3×2pt alone | Tempered (Wave 1) |
| **Intrinsic Alignments (IA) — baseline** | NLA-$z$ / TATT baseline + external LSx direct IA priors | Source size-split diagnostic + continuous sign-crossing $A_1(z)$ (see Wave 2) | True TATT biases NLA by $>1.4\sigma$ in $S_8$; adding high-$z$ `frostz` lenses + overlapping pairs self-calibrates per-bin linear IA at only $3\%$ $S_8$ penalty; LSx direct IA priors recover $\sim 80\%$ of the TATT penalty | Tempered (Wave 1) |
| **Non-Limber, RSD & magnification** | Exact non-Limber + Kaiser RSD (`pyccl` FKEM / `CAMB`, $\ell_{\rm limber}\ge 300$) and flux-perturbed $\alpha_{\rm mag}$ | Mandatory for all baseline $C_\ell^{gg}$ and $C_\ell^{g\kappa}$ predictions (CAMB vs FKEM cross-checked) | Omitting exact non-Limber + RSD biases $\Omega_m$ by $1.2\text{–}1.7\sigma$ ($0.4\text{–}0.7\sigma$ in 5-param $\Lambda$CDM). Omitting/mis-specifying magnification biases $S_8$ by $0.26\text{–}0.99\sigma$ on `frostz` ($0.75\sigma$ in $\Omega_m$ on LSx). Calibrated $\alpha_{\rm mag}$ priors pass $<0.15\sigma$ (LSx by $>100\times$; `frostz` at $0.06\text{–}0.10\sigma$) | Tempered (Wave 1) |
| **Lens tomography & photo-$z$ nuisances** | Combined `LSx + frostz DeepOpt` (6–8 lens bins, auto + cross-bin $w_{gg}$) with shift + stretch $(\Delta z_i, s_i)$ | Verified by 32/32 converged nonlinear MAP fits against non-Gaussian tail/outlier stress tests | Adding `frostz` in 6–8 bins boosts $(\Omega_m, S_8)$ FoM by $34\text{–}55\%$ over LSx-only and cuts high-$z$ source photo-$z$ and IA errors by $\sim 35\%$; cross-bin clustering shrinks lens $\Delta z$ errors by $48\text{–}64\%$. Shift+stretch keeps $S_8$ bias $<0.17\sigma$ at $<0.3\%$ error inflation | Tempered (Wave 1) |
| **Covariance & point-mass (PM)** | Curved-sky iNKA Gaussian on the true patchy mask + halo-model SSC + 1-halo cNG; exact analytic PM marginalization in $\gamma_t(\theta)$ | Hybrid shrinkage if mock covariances are used ($<0.8\%$ noise at $N_{\rm mocks}=200$) | Patchy-mask curved-sky mode-coupling dominates (naive $f_{\rm sky}$ inflates post-fit $\chi^2$ by $+30\%$ and underestimates $\sigma(\Omega_m)$ by $6.7\%$). Non-Gaussian terms widen $\sigma(S_8)$ by $+4.9\%$ ($+3.7\%$ SSC, $+1.3\%$ cNG). Analytic PM marginalization at $R_{\min}=4\text{–}6\,\text{Mpc}/h$ eliminates $>98\%$ of 1-halo/baryonic $\gamma_t$ bias ($\le 0.03\sigma$) | Tempered (Wave 1) |
| **Joint 2D 3×2pt + 3D full-shape** | Exact mode-separated joint 2D 3×2pt + 3D full-shape (`LSx` + high-$z$ `frostz` $\sigma_{\rm NMAD} \lesssim 0.01$) | Zero double-counting of transverse lens modes | Breaks the lensing $(\Omega_m, S_8)$ degeneracy nearly orthogonally: boosts $\Lambda$CDM FoM by $2.8\times$ and $(w_0, w_a)$ FoM by $3.7\times$ at $\sigma_{\rm NMAD}=0.01$ | Tempered (Wave 1) |

### Wave 2 — Mitigations, Multi-Probe Extensions & Blinding Protocol (Awaiting Independent Audit)

| Modeling Axis | Recommended Strategy | Robustness / Validation Gate | Headline Quantitative Finding | Audit Status |
|---|---|---|---|---|
| **Blue-IA zero-crossing mitigation** | Continuous 2-param linear Chebyshev $A_1(z)$ for unsplit fits + source size-split at $R_e = 4.6\,\text{kpc}$ (decoupling red-TATT density weighting from sign-crossing blue $A_1$) | Nonlinear MAP cross-checks; apply any external LSx IA prior only to the offset-immune size-split difference | Continuous linear Chebyshev keeps bias to $-0.03\sigma$ at $+0.2\%$ $\sigma(S_8)$ penalty (piecewise per-bin suffers $-0.39\sigma$ intra-bin bias with `frostz`). Size-split at $R_e=4.6\,\text{kpc}$ reduces bias to $0.06\sigma$, slightly improves $\sigma(S_8)$ ($-0.6\%$), and internally detects the crossing at $7.2\sigma$ | **Awaiting independent audit** |
| **5×2pt / 6×2pt CMB lensing** | UNIONS 3×2pt + Planck PR4 cross-correlations ($g\kappa_{\rm CMB}, \gamma\kappa_{\rm CMB}$) + full-sky Planck PR4 / ACT DR6 / SPT-3G $\kappa\kappa$ (and full-footprint LSx) | Exact northern-sky overlap accounting (UNIONS overlaps Planck PR4 only; ACT/SPT enter via $\kappa\kappa$ and out-of-UNIONS LSx) | Tightens $\sigma(S_8)$ by $33\text{–}45\%$ (down to $\sigma(S_8)\approx 0.0096$), cuts the 2-mode baryonic PCA precision penalty in half (making baryon-unbiased PCA2 competitive with baseline 3×2pt), and tightens high-$z$ shear/photo-$z$ and IA self-calibration by $20\text{–}35\%$ | **Awaiting independent audit** |
| **Beyond-$\Lambda$CDM: $(w_0, w_a)$, $\sum m_\nu$, $(\mu_0, \Sigma_0)$ & $E_G$** | Joint UNIONS 2D 3×2pt + LSx/high-$z$ 3D full-shape (same-galaxy 2D lensing + 3D RSD) | Benchmarked against DES Y6-like, KiDS-Legacy-like, and Planck + DESI DR2 | Flagship unique science case is modified gravity: orthogonal breaking of $(\mu_0, \Sigma_0)$ yields an $8.5\times$ FoM gain over DES Y6-like 2D and a $4.5\%$ direct $E_G$ test; also boosts Planck + DESI DR2 $(w_0, w_a)$ FoM by $32\%$ and reaches $\sigma(\sum m_\nu)=58\,\text{meV}$ | **Awaiting independent audit** |
| **Pre-unblinding & Muir blinding protocol** | 20-gate pre-unblinding checklist + Muir et al. (2020) `s8_only` blinding, $w$-anchored bias calibration, and strictly frozen reference covariance (`COV_POLICY="frozen-at-reference"`) | 6-audit CAMB + HMCode2020 verification + Hard Blinding Wall (`require_blind_stamp`) | Keeping $w(\theta)$ unshifted requires blinding $S_8$ alone (shifting $\Omega_m$ while freezing clustering inflates $\chi^2$ by $\sim 12$ and pulls $\Omega_m$ by $4\text{–}5\sigma$); anchoring galaxy bias eliminates bias-mismatch $\chi^2$ leaks; freezing the reference covariance prevents a $\sim 50$-point $\chi^2$ leak across the envelope; all null tests and split differences are machine-precision invariant | **Awaiting independent audit** |
| **Cluster 3×2pt + $w_{cg}$ joint forecast** | UNIONS 3×2pt + AMICO cluster counts $N(\lambda, z)$, cluster WL $\Delta\Sigma(R)$, and cluster–galaxy cross-clustering $w_{cg}$ ($r_p > 5\,\text{Mpc}$) with free selection amplitude + richness slope | Exact multi-tracer Knox + SSC joint covariance; 5 validation gates including nonlinear optical projection-bias injection | Adding AMICO clusters boosts $(\Omega_m, S_8)$ FoM by $63\%$ (and nearly halves $\sigma(w_0)$); $w_{cg}$ + 3×2pt self-calibrates optical selection bias to $2.2\%$ with no external prior and eliminates projection-induced cosmology bias at $<2\%$ FoM cost | **Awaiting independent audit** |

## Directory Layout

```text
papers/tomographic/3x2pt/theory/
├── README.md                              # This executive synthesis (Wave 1 + Wave 2)
├── data/nz/                               # Bundled forecast n(z) tables (UNIONS v2 4-bin sources, LSx v0.92 5-bin lenses)
├── results/                               # Distilled Wave 1 + Wave 2 JSON summary tables
│   ├── ia_misspecification_matrix.json
│   ├── ia_self_calibration.json
│   ├── blue_ia_zero_crossing_mitigation.json
│   ├── cmb_6x2pt_forecast_results.json
│   ├── photoz_nuisance_stress_test.json
│   └── tomography_design_summary.json
├── covariance_budget/                     # Wave 1: Covariance (G+SSC+cNG), patchy-mask iNKA, hybrid shrinkage & PM marginalization
├── joint_3d_fullshape/                    # Wave 1: Joint 2D 3x2pt + 3D full-shape (LSx + high-z frostz) forecast suite
├── beyond_lcdm_extensions/                # Wave 2: w0-wa, sum(m_nu), (mu0, Sigma0), and direct E_G gravity test
├── blinding_protocol/                     # Wave 2: Muir et al. (2020) 3x2pt blinding module, tests & 6-audit verification
├── cluster_wcg_forecast/                  # Wave 2: Joint UNIONS 3x2pt + AMICO/redMaPPer cluster (N + WL + w_cg) forecast
├── ia_3x2pt_engine.py                     # Wave 1+2: 1-loop TATT, red/blue IA, and continuous Chebyshev A1(z) engine
├── run_ia_misspecification.py             # Wave 1: IA misspecification matrix runner
├── run_ia_self_calibration.py             # Wave 1: IA self-calibration & size-split runner
├── run_blue_ia_mitigation.py              # Wave 2: Blue-IA zero-crossing mitigation benchmark
├── plot_blue_ia_mitigation.py             # Wave 2: Blue-IA mitigation figure generator
├── cmb_6x2pt_forecast.py                  # Wave 2: 5x2pt / 6x2pt CMB lensing (Planck PR4 + ACT DR6 + SPT-3G) forecast
├── test_cmb_6x2pt.py                      # Wave 2: Unit & physics-invariant tests for 6x2pt CMB lensing
├── nonlimber_rsd_mag_lib.py               # Wave 1: Exact non-Limber (FKEM/CAMB), RSD & magnification library
├── audit_nonlimber_rsd_mag.py             # Wave 1: Full non-Limber / RSD / magnification bias audit
├── test_nonlimber_rsd_mag.py              # Wave 1: CAMB vs pyccl FKEM & covariance verification tests
├── photoz_tomo_core.py                    # Wave 1: Core 3x2pt + cross-bin clustering engine for photo-z & tomography
├── tomography_design_study.py             # Wave 1: Lens tomographic binning comparison (LSx vs LSx+DeepOpt/high-z)
├── photoz_nuisance_stress_test.py         # Wave 1: Shift vs shift+stretch vs outlier/PCA photo-z stress tests + MAP
├── scale_cuts_baryons.py                  # Wave 1: 1-loop EFT bias & baryonic feedback (HMCode/BAHAMAS/FLAMINGO/BCM/PCA)
├── plot_scale_cuts_baryons.py             # Wave 1: Diagnostic figure generator for scale cuts & baryons
└── test_theory_smoke.py                   # Unified smoke & invariant test suite covering all Wave 1 + Wave 2 modules
```

## Running Tests & Linting

From the repository root (in an environment with `pyccl`, `camb`, `healpy`, `scipy`, `numpy`, `matplotlib`, `pyyaml`, `pytest`):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
PYTHONPATH=papers/tomographic/3x2pt/theory:papers/tomographic/3x2pt/theory/blinding_protocol \
pytest -o addopts="" -v \
  papers/tomographic/3x2pt/theory/test_theory_smoke.py \
  papers/tomographic/3x2pt/theory/test_nonlimber_rsd_mag.py \
  papers/tomographic/3x2pt/theory/test_cmb_6x2pt.py \
  papers/tomographic/3x2pt/theory/blinding_protocol/test_muir_blinding.py

ruff check papers/tomographic/3x2pt/theory/
ruff format --check papers/tomographic/3x2pt/theory/
```
