# UNIONS 3×2pt + Beyond-2pt: SBI vs Gaussian Likelihood Audit (Wave 4)

Quantifies where the standard fixed-covariance Gaussian likelihood breaks down for UNIONS v2.0.0 (4-bin sources, 4,800 deg²) × LSx v0.92 (5-bin lenses, 4,099 deg²) 3×2pt and beyond-2pt (aperture-mass peaks + wavelet scattering) compared to exact multi-field Wishart likelihoods and Simulation-Based Inference (pure-JAX Ensemble MDN-NPE with orthonormalized MOPED + quadratic score compression).

## Headline Decision Matrix

All numbers below are taken directly from `../results/sbi_vs_gaussian_audit_results.json`.

| Observable / Regime | Fixed-$C$ Gaussian vs Exact / SBI | TARP ECE (`G_fix` / Ref) | Verdict |
|---|---|---|---|
| **Cosmic shear 2pt ($C_\ell^{\kappa\kappa}$)**: `first` ($\ell\ge 300$), `mid` ($\ell\ge 100$), `wide` ($\ell\ge 20$) | $S_8$ RMS shift $0.049\text{–}0.061\sigma$ (at MC floor), width err $0.0\text{ to }+0.2\%$ | `0.007–0.011` vs `0.006–0.010` (Wishart) | **Gaussian exact ($<0.1\sigma$)** |
| **Cosmic shear low-$\ell$ only** ($\ell \in [20, 150]$, $\nu_{\min}^{\rm patchy}=82.1$) | $S_8$ RMS shift $0.074\sigma$, width err $+0.5\%$ (varying-$C$ Gaussian worse at $0.132\sigma$ via Carron 2013) | `0.015` vs `0.015` (Wishart) | **Gaussian safe ($<0.1\sigma$); avoid naive $C(\theta)$ Gaussian** |
| **Real-space $\xi_+(\theta)$** ($[2.5', 250']$ and large-angle $[60', 250']$) | TARP `0.007` (cov68 `0.674–0.679`); width agrees with SBI to $0.9\text{–}4.3\%$ | `0.007` vs `0.009–0.013` (SBI) | **Gaussian safe** |
| **LSx galaxy clustering $C_\ell^{gg}$** ($\ell \in [20, 500]$, $\nu_{\min}^{\rm patchy}=70.1$) & **Full 9-field 3×2pt** ($\ell \ge 20$) | $S_8$ RMS shift **$0.144\text{–}0.216\sigma$**, width err $-1.2\text{ to }-2.0\%$ (patchy mask reduces $\nu_{\rm eff}$ by $27.2\%$ at $\ell\approx 29$) | `0.010–0.017` vs `0.006–0.016` (Wishart) | **Exceeds $0.1\sigma$ at $\ell_{\min}=20$**: use exact Wishart / Hamimeche–Lewis or cut $\ell_{\min}^{gg} \gtrsim 50$ |
| **Blinded / offset fiducial $C_{\rm fid}$** ($\pm 3\sigma$ $S_8$ offset in 3×2pt) | $\sigma(S_8)$ drifts monotonically from $-1.5\%$ ($-3\sigma$) to $-0.1\%$ ($0\sigma$) to $+1.4\%$ ($+3\sigma$); TARP cov68 `0.676–0.680` | `0.008–0.012` vs `0.014` (Wishart) | **Mild ($\le 1.5\%$ width drift)**: update $C_{\rm fid}$ once at unblinded MAP |
| **Full-UNIONS (4,800 deg²) moderate peaks ($\nu\in[0.5,3.5)$) & wavelets ($S_1, S_2$)** | CLT suppresses skewness ($\max|\text{skew}| = 0.25$); `G_fix` TARP `0.009–0.010` matches SBI (`0.009–0.011`) | `0.009–0.010` vs `0.009–0.011` (SBI) | **Gaussian calibrated if $N_{\rm mocks} \gg N_d$ + Hartlap** |
| **High-SNR lensing peaks ($\nu \ge 3.5$)** & **Joint 2pt + peaks + wavelets (122 dims)** | $\max|\text{skew}| = 9.85$ (Poisson rare-event tail); `G_fix` shifts $0.204\text{–}0.221\sigma$ vs SBI (`ECE=0.005–0.015`); `G_var` degrades (`ECE=0.024–0.029`); **without Hartlap at $N_{\rm mocks}=160$, `G_fix` collapses to `ECE=0.125` and underestimates $\sigma(S_8)$ by ~40%** (`0.0050` vs `0.0088`) | `0.014–0.016` (Hartlap 600 mocks) / **`0.125`** (160 mocks) vs **`0.005–0.015`** (SBI) | **Genuinely requires SBI (NPE + orthonormalized MOPED)** |

*Note on `G_fix` vs `SBI` width on 122-dim `joint_2pt_peaks_wavelets`*: With 600 fiducial mocks (`hartlap = 0.795`), the 122-dim MOPED compressor incurs a small ~5–8% compression-noise width inflation relative to `G_fix` (`0.0088` vs `0.0081`), while `G_fix` remains globally calibrated (`ECE = 0.016`) only when Hartlap-debiased with $N_{\rm mocks} \gg N_d$. In practice, because beyond-2pt lacks an analytic covariance, SBI avoids both the $O(10^3\text{–}10^4)$-mock covariance bottleneck and rare-peak Poisson non-Gaussianity simultaneously.

## Modules

- `unions_3x2pt_forward.py` — 9-field UNIONS v2 × LSx v0.92 `pyccl` bicubic-spline emulator, exact decoupled curved-sky patchy-mask $\nu_b^{\rm patchy}$, Bartlett multi-field Wishart sampler, real-space Hankel transforms, and both 2D grid and continuous Laplace-centered Student-$t$ importance-sampled posteriors.
- `beyond2pt_jax_sim.py` — Pure-JAX vectorized 48-patch (4,800 deg²) 4-bin shifted-lognormal weak-lensing forward simulator calibrated to `narcissus.nbody` River 3 Wave 4 skewness, measuring 2pt $C_\ell$, multi-scale aperture-mass peaks, and 2D wavelet scattering ($S_1, S_2$).
- `sbi_npe_and_calibration.py` — Exact TARP (Lemos et al. 2023), SBC (Talts et al. 2018), classical orthonormalized MOPED + $O(1)$ quadratic score compressor, and pure-JAX Ensemble Conditional MDN-NPE.
- `run_sbi_vs_gaussian_audit.py` — Reproducible 4-experiment audit driver writing `../results/sbi_vs_gaussian_audit_results.json` and `out/sbi_vs_gaussian_audit_summary.png`.
- `test_sbi_vs_gaussian_audit.py` — Physics and statistical invariant pytest suite (4/4 passing).

## Reproduction

```bash
/Users/midna/Documents/work/unions_3x2pt/.venv/bin/pytest -v -o addopts="" papers/tomographic/3x2pt/theory/sbi_likelihood_audit/test_sbi_vs_gaussian_audit.py
/Users/midna/Documents/work/unions_3x2pt/.venv/bin/python papers/tomographic/3x2pt/theory/sbi_likelihood_audit/run_sbi_vs_gaussian_audit.py
```
