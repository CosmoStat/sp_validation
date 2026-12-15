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
| `depth_invariant_selection.py`, `wave8_depth_invariant_mocks.py`, `wave8_prep_and_calibrate_nz.py`, `wave8_measure_depth_invariant_frostz.py`, `wave8_eval_real_frostz.py` | River 2 Wave 2 depth-invariant `frostz` lens selection (local-percentile `(depth, seeing)` stratification, depth-decorrelated `σ_z/σ_{z,pred}(SP)`, bright `i<21.5`, 4-bin vs 5-bin), `narcissus.population` spatial-depth mock validation, spec-$z$ `n(z)` calibration, and strictly-blinded real UNIONS 3×2pt measurements |
| `wave8_lsx_l5_diagnosis.py`, `wave8_lsx_l5_mitigations.py`, `wave8_lsx_l5_xcov_and_loo.py`, `make_wave8_r2w2_figures.py` | Root-cause diagnosis and mitigation of 14-tracer `drop_lsx_L5 = -3.14σ` (conditioned-field decomposition, surgical probe drops, scale/`n(z)`/`α_mag`/cross-covariance elimination matrix, and 10-bin LOO verification) |
| `tests/test_3x2pt_validation.py` | 11 unit tests for blinding enforcement, scale-cut monotonicity, Burst 4 & Burst 5b bright-star mask geometry/bitmask, correlation-space Ledoit-Wolf conditioning, `sigma_dz_total` lookup, Wave 6 blinded shift packaging, depth-invariant selection operators, and conditioned-residual / cross-block damping algebra |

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
- **River 2 Wave 2 Depth-Invariant `frostz` Lens Selection & `drop_lsx_L5` Closure (Strictly Blind):**
  - **Depth-invariant `frostz` selection:** On 6 `narcissus.population` spatial-depth mocks, `raw_deepopt` blows up `w(θ)` to `χ²/ν = 145.35 / 103.71` raw (`24.63 / 12.67` neural `w_sys`), whereas local-percentile **`depth_stratified_q70`** collapses depth coupling `116×` (`+0.1041 → +0.0009`) and drops `w(θ)` to `1.60 / 0.74` raw (`1.06 / 0.56` neural, null oversubtraction `0.019`). On 22.5M real `clean_5b + tier2_recommended` UNIONS lenses, `depth_stratified_q70` cuts depth coupling `63×` (`+0.0734 → +0.0012` per `σ_depth`), tightens spec-$z$ `σ_NMAD` (`0.0234 → 0.0186`), cuts outliers `5.1×` (`6.59% → 1.28%`), shrinks per-bin `n(z)` widths `21%–47%`, passes `w(θ ≤ 100')` cleanly at `χ²/ν = 0.91` (`γ_t = 0.56`, `rhat = 1.0064`), and tightens blinded `σ(Ω_m)` by **19.1%** (`0.0183 → 0.0148`) and `σ(S_8)` by **2.8%–4.9%** (`0.0142 → 0.0138 / 0.0135` for stratified/decorrelated), while `bright_i21p5` fails in L5 (`b1 → 3.5` BCGs, `N_spec_deep = 32`).
  - **`drop_lsx_L5 = -3.14σ` diagnosis & mitigation:** Standalone `LSx` passes all 5 bins (`drop_lsx_L5 = -0.71σ` in `Ω_m`). Conditioned residuals and surgical drops prove 100% of the pull is a shared-volume clustering collision between `w_lsx(L5)` (`z ≈ 0.49`, `<z>_cond = -3.48`) and `w_frostz(L3)` (`z ≈ 0.52`, `<z>_cond = +4.22`) at `r_max = 0.698` (`drop_w_only = -3.98σ` vs `drop_gt_only = -0.20σ`; scale cuts, DESI `n(z)`, wide `dz_lsx_5`, and `α_mag` all leave it `-3.14σ` to `-3.73σ`, while damping `LSx × frostz` cross-covariance collapses it `×0.5 → -1.71σ`, `×0.0 → +0.93σ`). Dropping only the 7 redundant `w_lsx(L5)` points (`drop_w_lsx_L5_keep_gt`, keeping all 48 `γ_t,lsx(L5)` points) closes `drop_lsx_L5` to `+0.55σ` in `Ω_m` / `-0.34σ` in `S_8` with all 10 lens-bin LOO tests converged (`rhat ≤ 1.0092`, `σ(S_8) = 0.0131`, `σ(Ω_m) = 0.0179`).

## Running Unit Tests

```bash
pytest -o addopts="" -v papers/tomographic/3x2pt/blinded_validation/tests/test_3x2pt_validation.py
```
