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
| `tests/test_3x2pt_validation.py` | Unit tests for blinding enforcement, scale-cut monotonicity, bright-star mask geometry, correlation-space Ledoit-Wolf conditioning, and `sigma_dz_total` lookup |

## Key Validation Status (Strictly Blind)

- **LSx v0.92 3×2pt:** Passes all 24 blinded gates (`χ²/ν = 576.3 / 620.7 = 0.929`, `p = 0.90`).
- **`frostz` 5-band `mb_mlp_cv` 3×2pt:** Full 3×2pt closes at `χ²/ν = 0.972 (p = 0.695)`. Wave 5 closed all three remaining anomalies:
  1. **`w(θ)` excess (`χ²/ν = 1.99`):** Lives strictly at `θ > 100'`; cutting `θ_max = 100'` collapses `w(θ)`-only to `χ²/ν = 0.84 (p = 0.755)`.
  2. **`drop_L2 = -3.43σ` & `drop_L5`:** Driven by a 76.6% selection mismatch in L2 against the DeepOpt SOM $n(z)$, a missing `sigma_dz_som` key fallback (`0.010` vs `sigma_dz_total = 0.02298`, now fixed in `theory_3x2pt.py`), and `nz_som_all` vs `nz_som_deep`. Using `nz_som_deep + sigma_dz_total` (`drop_L2 = -2.10σ`, `drop_L5 = +2.47σ`) or `EFT 8/6 Mpc/h` (`-1.35σ / +2.92σ`) passes both `< 3σ`. Raw `σ_z/(1+z) ≤ 0.035, odds ≥ 0.7` cuts restore physical `b_1 ≈ 1.43` and halve `ΔΩ_m` (`+0.023`), but strongly couple to depth (`w_std = 0.30`) and inflate `w(θ)` to `χ²/ν = 5.74` — so magnitude-limited `5b_mlp` with re-calibrated SOM $n(z)$ + `θ_max = 100'` + `G < 10` bright-star spike masking (`4.06%` area cost, confirming `1.18%` lens depletion in spikes) is the recommended baseline.
  3. **Blinded `ΔΩ_m` & 14-tracer covariance:** `ΔΩ_m` collapses 81% at `R_min = 12 Mpc/h` (`+0.0496 → +0.0093`, ~`0.5σ` parity with LSx). Raw `cond(C) = 1.56×10¹¹` is dominated by the `10⁵` `ξ±/w` scale span (`cond(R) = 28,774`); correlation-space Ledoit-Wolf shrinkage (`λ = 0.02`) cuts `cond(R)` 9.6× to `3,012` with `rhat_max = 1.0071 < 1.01`, `χ²/ν = 0.915 (p = 0.973)`, and `+17.6%` tighter `σ(Ω_m)` over LSx.

## Running Unit Tests

```bash
pytest -o addopts="" -v papers/tomographic/3x2pt/blinded_validation/tests/test_3x2pt_validation.py
```
