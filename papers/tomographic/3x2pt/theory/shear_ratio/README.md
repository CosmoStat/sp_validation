# UNIONS 3×2pt Small-Scale Shear-Ratio (SR) Likelihood & Diagnostics

Differentiable JAX implementation of a DES Y3/Y6-style small-scale Shear-Ratio (SR) likelihood for UNIONS v2.0.0 4-bin (and 8-bin size-split at $R_e = 4.6\,\text{kpc}$) sources crossed with LSx v0.92 and `frostz` DeepOpt lenses over $R \in [2, 6]\,\text{Mpc}/h$ (strictly disjoint from the fiducial UNIONS 3×2pt scale cut $R_{\min} = 6\,\text{Mpc}/h$).

## Modules

- `shear_ratio_likelihood.py`: JAX-differentiable (`jit`, `jacfwd`, `value_and_grad`) SR likelihood including exact bin-averaged Hankel transforms ($\bar{J}_2$, $\bar{J}_0$), lens magnification ($mG + mI$ with measured LSx/`frostz` $\alpha_{\rm mag}$), boost factors ($B_{ij}(\theta) = 1 + w_{gs}(\theta)$ + calibration uncertainty), 1-loop FAST-PT TATT templates, sign-crossing Chebyshev $A_1(z)$, and full Gaussian small-scale $\gamma_t$ covariance propagated to ratios via exact JAX Jacobian.
- `run_shear_ratio_study.py`: Runs Study 1 (cosmology, 1-loop EFT bias, point-mass, baryonic feedback, and systematics cancellation audit) and Study 2 (photo-$z$ & IA self-calibration, unsplit and size-split blue-IA zero-crossing detection, and joint 3×2pt + SR forecasts), writing `../results/shear_ratio_study_summary.json`.
- `plot_shear_ratio.py`: Generates the 3-panel diagnostic figure `../results/shear_ratio_diagnostics_summary.png` (untracked).
- `test_shear_ratio.py`: Pytest unit & physical invariant suite (`pyccl` oracle cross-check, 1-loop TATT normalization, JAX autodiff vs FD Jacobian, exact linear bias cancellation, zero-bias MAP closure, and 10k-draw MC ratio-bias verification).

## Running

```bash
uv run --with pyccl --with fast-pt --with jax --with scipy --with numpy --with pytest \
  pytest papers/tomographic/3x2pt/theory/shear_ratio/test_shear_ratio.py -v -o addopts=""

uv run --with pyccl --with fast-pt --with jax --with scipy --with numpy --with camb \
  python3 papers/tomographic/3x2pt/theory/shear_ratio/run_shear_ratio_study.py
```
