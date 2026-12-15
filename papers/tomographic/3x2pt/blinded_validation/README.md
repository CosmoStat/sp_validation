# Strictly Blinded UNIONS v2.0.0 Tomographic 3×2pt Validation Suite

This directory holds the strictly blinded UNIONS v2.0.0 tomographic 3×2pt analysis and pre-unblinding validation suite for **LSx v0.92** and **`frostz` DeepOpt** lens samples, scoped strictly to the **tomographic 3×2pt paper** (`papers/tomographic/3x2pt/`).

## Scope & Repository Boundaries

- **3×2pt paper only:** All scripts here target the UNIONS tomographic 3×2pt analysis (`ξ±`, `γ_t`, `w(θ)`, null tests, internal consistency, and blinded chains). Production cosmic-shear $n(z)$ and image simulations remain in the cosmic-shear catalogue lane; reusable JAX forward-model and multi-band `w_sys` libraries live in `cailmdaley/narcissus`.
- **Hard Blinding Wall:** Every real-data measurement passes through `blinding.py` (`apply_blind_atomic`, `BLIND_MODE = "muir-3x2pt-w-invariant"`), which keeps $w(\theta)$ strictly invariant while shifting $(\xi_\pm, \gamma_t)$ with a sealed cryptographic seed. Inference loaders enforce `require_blind_stamp`; saved chains are strictly zero-centered (`|mean(ΔΩ_m)| < 1e-12`, `|mean(ΔS_8)| < 1e-12`). Never commit `.blind_secret.json` or unblinded real-data cosmology.

## Module Overview

| Module / Script | Role |
|---|---|
| `blinding.py` | Sealed Muir-style 3×2pt blinding (`w(θ)`-invariant) and `require_blind_stamp` enforcement |
| `theory_3x2pt.py` | 1-loop EFTofLSS + HMCode2020 baryon 3×2pt theory engine and scale-cut masks (`sigma_dz_total` calibrated) |
| `stage_v_and_cov.py` | Analytic Gaussian + SSC + CNG covariance and Fisher-whitened MCMC (`run_whitened_mcmc`) |
| `stage_sd_null_tests.py`, `measure_d6_splits.py` | 24 DES/KiDS/HSC-grade null, B-mode, boost, and footprint-split tests |
| `stage_p_blinded_chains.py` | Strictly blinded 3×2pt chains, P1–P5 validation gates, and model-robustness sweeps |
| `wave3_*.py`, `wave4_*.py` | LSx cross-probe covariance closure, multi-band `u/g/r/i/z/z2` neural `w_sys`, flux-perturbed `α_mag`, and joint 14-tracer `LSx + frostz` |
| `wave5_frostz_closure.py`, `wave5_joint_only.py` | Root-cause closure of `frostz` `w(θ)` (`θ_max = 100'`), `drop_L2/L5`, blinded `ΔΩ_m` scale-cut ladder, and correlation-space Ledoit-Wolf 14-tracer covariance conditioning (`rhat_max = 1.0071 < 1.01`) |
| `wave5_prep_deepopt_lenses.py`, `wave5_brightstar_and_deepopt.py`, `wave5_eval_deepopt_fast.py` | Delta Burst 4 Gaia DR3 bright-star diffraction-spike (`G < 10`) & `6.5'` optical ghost-ring (`G < 8`) mask test and `frostz` DeepOpt selection-mismatch audit |
| `bright_star_mask.py`, `wave6_bstar_and_splits_measure.py`, `wave6_bstar_eval.py` | Delta Burst 5b Gaia DR3 `tier2_spikes_only` (`G < 11`) and `tier2_recommended` (`G < 11` spikes + `G < 8` `6.5'` ghost ring) NSIDE=4096 bitmask + analytic mask, real `frostz` 5-band re-measurement, and half-footprint split measurements |
| `wave6_internal_consistency_matrix.py`, `make_wave6_figures.py` | Full DES Y3/Y6-grade strictly-blinded 36-test internal-consistency matrix (tomographic LOO, North/South, seeing, depth, `θ_max`, `EFT 8/6` vs `12/12` vs `Linear 12/12`, `TATT` vs `NLA`, fixed vs flux-perturbed `α_mag`) on standalone `frostz` and 14-tracer `LSx + frostz` (`λ = 0.02`, `rhat_max < 1.01`) |
| `wave7_lsx3d_joint_validation.py`, `make_wave7_figures.py`, `job_w7_lsx3d_joint.sbatch` | Strictly blinded Joint LSx v0.92 3D $P_0, P_2(k)$ (`0.15–0.35`, `0.35–0.55`, depth-stratified `spx_nobs` 3-tier Lorentzian photo-$z$ damping via `narcissus.fullshape`) + UNIONS 3×2pt (`frostz` 5-band + `LSx` `γ_t`, `w_lsx` dropped) compatibility & sensitivity suite (`k_max`, depth-tier splitting, `w_cv`, Gaussian vs Lorentzian, z-slice LOO) |
| `tests/test_3x2pt_validation.py` | 12 unit tests for blinding enforcement (including 3D `w`-consistent blinding), scale-cut monotonicity, Burst 4 & Burst 5b bright-star mask geometry/bitmask, correlation-space Ledoit-Wolf conditioning, `sigma_dz_total` lookup, Wave 6 & Wave 7 blinded shift/tension packaging, and zero `w_lsx` double-counting |

## Key Validation Status (Strictly Blind)

- **LSx v0.92 3×2pt:** Passes all 24 blinded gates (`χ²/ν = 576.3 / 620.7 = 0.929`, `p = 0.90`).
- **`frostz` 5-band `mb_mlp_cv` 3×2pt:** Full 3×2pt closes at `χ²/ν = 0.972 (p = 0.695)`. Wave 5 closed all three remaining anomalies:
  1. **`w(θ)` excess (`χ²/ν = 1.99`):** Lives strictly at `θ > 100'`; cutting `θ_max = 100'` collapses `w(θ)`-only to `χ²/ν = 0.84 (p = 0.755)`.
  2. **`drop_L2 = -3.43σ` & `drop_L5`:** Driven by a 76.6% selection mismatch in L2 against the DeepOpt SOM $n(z)$, a missing `sigma_dz_som` key fallback (`0.010` vs `sigma_dz_total = 0.02298`, now fixed in `theory_3x2pt.py`), and `nz_som_all` vs `nz_som_deep`. Using `nz_som_deep + sigma_dz_total` (`drop_L2 = -2.10σ`, `drop_L5 = +2.47σ`) or `EFT 8/6 Mpc/h` (`-1.35σ / +2.92σ`) passes both `< 3σ`.
  3. **Blinded `ΔΩ_m` & 14-tracer covariance:** `ΔΩ_m` collapses 81% at `R_min = 12 Mpc/h` (`+0.0496 → +0.0093`, ~`0.5σ` parity with LSx). Correlation-space Ledoit-Wolf shrinkage (`λ = 0.02`) cuts `cond(R)` 9.6× to `3,012` with `rhat_max = 1.0071 < 1.01`.
- **Wave 6 Bright-Star Re-Measurement & Pre-Unblinding Internal-Consistency Matrix:**
  - Applying Delta Burst 5b `tier2_recommended` (`G < 11` spikes + `G < 8` `6.5'` ghost ring, `4.71%` area / `4.17%` lenses on `clean_5b`) directly to real `frostz` lenses and randoms improves `w(θ ≤ 100')` (`χ²/ν: 0.807 → 0.615, p = 0.942` at `EFT 8/6`; `1.018 → 0.856` at `EFT 4/4`), collapses `EFT 4/4` `drop_L2` (`-2.08σ → -0.50σ`), keeps `γ_t` clean (`χ²/ν = 0.430`), and shifts blinded fiducial cosmology by only `ΔS_8 = +0.00013 (+0.01σ)`, `ΔΩ_m = -0.00646 (-0.35σ)`.
  - **Standalone `frostz` 5-band** (`tier2_recommended`, `EFT 8/6`, `θ ≤ 100'`, `nz_som_deep`, `sigma_dz_total`, flux-perturbed `α_mag`): **17/17** internal-consistency tests pass `< 2.1σ` (`drop_L1..L5`, `drop_S1..S4`, `North vs South` `-0.56σ / +0.40σ`, `Seeing` `+0.19σ / +0.75σ`, `Depth` `-0.16σ / -0.72σ`, `θ_max 250' vs 100'`, `EFT 12/12`, `Linear 12/12`, `TATT vs NLA` `+0.03σ / +0.01σ`, `fixed α_mag`), all `rhat_max ≤ 1.0097 < 1.01`, `χ²/ν = 0.774 (p = 1.000)`.
  - **14-tracer `LSx + frostz`** (`λ = 0.02`, `cond(R) = 2,567`, `χ²/ν = 0.753`, `rhat_max = 1.0053`): **19/19** pass `< 2.0σ` in `S_8` (`TATT vs NLA = -0.03σ`, `EFT 12/12 = -0.57σ`, `fixed α_mag = -1.44σ`), and **17/19** pass `< 2.0σ` in `Ω_m` (the two `> 3σ` `Ω_m` pulls are `θ_max 250' vs 100'` at `-3.89σ`, confirming the `θ ≤ 100'` cut is mandatory, and `drop_lsx_L5` at `-3.14σ`).
- **Wave 7 Strictly Blinded Joint `LSx 3D P_ell(k)` + `UNIONS 3×2pt` Validation:**
  - Certified on noiseless theory-as-data + throwaway-blind mock (`χ²_3D = 0.0001`, 3D-vs-2D tension `(-0.10σ S_8, -0.11σ Ω_m)`, `PTE = 0.993`, `rhat = 1.0082`), establishing that 3D galaxy clustering must use $w(\theta)$-consistent Muir blinding (`shift_omega_m=False`, shifting $S_8$ identically to lensing) to avoid an artificial `3σ` $\Omega_m$ tension against unshifted $w(\theta)$.
  - On real blinded data (dropping redundant 2D `w_lsx(θ)` and excluding `z < 0.15`), 3-tier `spx_nobs` depth-stratified `LSx 3D P_0, P_2(k)` (`k ≤ 0.20 h/Mpc`, Lorentzian photo-$z$ kernel, `χ²/ν = 0.355`) and `UNIONS 3×2pt` (`χ²/ν = 0.741`) agree to **`ΔS_8/σ = -0.24σ`, `ΔΩ_m/σ = -0.06σ`, 2D `χ² = 0.057`, `PTE = 0.972`**, giving a clean joint fit (`χ²/ν = 0.607, p = 1.000, rhat = 1.0057`).
  - **Real blinded precision gains vs angular 3×2pt:** `σ(S_8)` `0.0135 → 0.0130` (`1.03×` vs Wave 5 mock `1.04×`), `σ(Ω_m)` `0.0178 → 0.0068` (`2.61×` vs Wave 5 mock `2.07×`), `FoM(S_8, Ω_m)` `4,184 → 11,456` (`2.74×` vs Wave 5 mock `2.03×`; `2.89×` vs 14-tracer 2D).
  - **Sensitivity checks (all 12 fits `rhat_max ≤ 1.0091`):** stable across `k_max = 0.15` vs `0.20 h/Mpc` (`ΔS_8 = -0.23σ`, `ΔΩ_m = +1.37σ`), `w_cv` vs `r2` (`+0.10σ / -0.26σ`), unstratified vs `spx3` (`-0.10σ / -0.24σ`, though unstratified has 7× larger nonlinear surrogate error), and `z1_mid` vs `z2_high` LOO (`< 0.5σ`), while a Gaussian photo-$z$ kernel fails catastrophically (`χ²/ν = 2.175, Δχ² = +1870, ΔS_8 = -3.3σ, ΔΩ_m = +4.6σ`), proving Lorentzian radial damping is mandatory.

## Running Unit Tests

```bash
pytest -o addopts="" -v papers/tomographic/3x2pt/blinded_validation/tests/test_3x2pt_validation.py
```
