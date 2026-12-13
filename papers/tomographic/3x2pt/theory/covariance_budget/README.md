# UNIONS 3×2pt Covariance & Small-Scale Non-Locality Budget

Low-compute theory study quantifying the covariance and small-scale non-locality budget for the UNIONS v2 (4 source bins, ~4,800 deg²) × LSx v0.92 (5 lens bins, 4,099 deg²) 3×2pt analysis (`config/unions_v2_lsx.yaml`).

## Scripts

1. **`unions_setup.py`** — Shared UNIONS v2 × LSx v0.92 survey loader, `pyccl` + CAMB (`HMCode2020_feedback`) cosmology builder, `sqrt(ell)` bandpowers, and `first`/`mid`/`wide` scale cuts.
2. **`masks_and_coupling.py`** — Builds three equal-area footprint geometries (`cap`, UNIONS-like 2-lobe + 12%-hole `patchy`, and 3-lobe + 22%-hole `fragmented` stress test) at `nside = 512`, computes mask power spectra `W_ell` and exact curved-sky Gauss-Legendre spin-0 mode-coupling matrices `M^{00}` and iNKA bandpower kernels `Xi_{bb'}` (`out/masks_wl.npz`).
3. **`cov_budget_harmonic.py`** — Computes full 27-pair 3×2pt harmonic-space Gaussian (`f_sky` and decoupled curved-sky iNKA), halo-model SSC (using each mask's `sigma_B^2(z)`), and 1-halo cNG covariances, and evaluates `sigma(S_8)`, `sigma(Omega_m)`, `E[chi^2_truth]/N_d`, and post-fit `E[chi^2_min]/dof_eff` across `first`, `mid`, and `wide` cuts (`out/harmonic_budget.json`).
4. **`mock_noise_and_hybrid.py`** — Evaluates Hartlap (2007), Dodelson & Schneider (2013), Percival et al. (2014/2022), and Sellentin & Heavens (2016) mock-covariance noise as a function of `N_mocks` (`N_d = 259, 315, 385, 495`), plus direct Wishart Monte Carlo validation of pure-mock vs Pope & Szapudi / Ledoit-Wolf hybrid shrinkage toward the analytic `G_iNKA + SSC` target (`out/mock_noise_hybrid.json`).
5. **`point_mass_marginalization.py`** — Builds real-space UNIONS 3×2pt (`w`, `gamma_t`, `xi_+`, `xi_-` on 20 log-spaced `theta in [2.5, 250]'` bins) with exact closed-form real-space pure noise + Hankel CV/mixed/SSC covariance, and quantifies exact analytic Sherman-Morrison-Woodbury point-mass marginalization (MacCrann et al. 2020) — both `S_8`/`Omega_m` information cost and bias elimination against enclosed 1-halo mass, strong baryons (`logT_AGN = 8.3`), and 1-halo nonlinear galaxy-matter bias (`out/point_mass_budget.json`).

## Running

```bash
# Step 1: mask power spectra & curved-sky iNKA kernels (requires healpy)
/path/to/healpy-venv/bin/python masks_and_coupling.py

# Steps 2-4: cosmology, covariance budget, mock noise, point-mass (requires pyccl + camb)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /path/to/camb-pyccl-venv/bin/python -u cov_budget_harmonic.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /path/to/camb-pyccl-venv/bin/python -u mock_noise_and_hybrid.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /path/to/camb-pyccl-venv/bin/python -u point_mass_marginalization.py
```

Note: Setting `OPENBLAS_NUM_THREADS=1` prevents BLAS thread contention on Apple Silicon during repeated dense matrix inversions.
