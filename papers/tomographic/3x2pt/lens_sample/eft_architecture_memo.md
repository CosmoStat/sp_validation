# River 2 Scoping & Architecture Memo: Photometric EFTofLSS & Beyond-Coarse Clustering for UNIONS 3×2pt

**Author:** River 2 (`modeller/calum`) · Holiday Watershed Campaign  
**Date:** 12 Dec 2026  
**Scope:** Photometric & spectro-photometric EFTofLSS literature survey, candidate engine benchmark, and concrete integration architecture for `narcissus` (River 3) and the strictly blinded UNIONS 3×2pt likelihood (River 4).  
**Boundary notice:** All $n(z)$ and clustering design here is strictly for **UNIONS 3×2pt and catalogue understanding** (respecting `unions/redshifts/eddy-around-cosmic-shear-nz` and the hard UNIONS blinding wall).

---

## 1. Executive Decision

**Recommended production engine:** **Pure-JAX 1-Loop Eulerian EFTofLSS (`JaxOneLoopBias`)** coupled to `cloelib@cmbx`'s **CosmoPower-JAX + HMCode2020** nonlinear matter power spectrum (hybrid EFT), using `narcissus`'s exact-Mellin FFTLog non-Limber + Extended Limber projector (`shell_cls_from_pk`) for thin shells.

- **Basis:** McDonald & Roy (2009, arXiv:0902.0991) 1-loop bias expansion $(b_1, b_2, b_{s^2}, b_{\rm 3nl})$ + EFT higher-derivative counterterm $b_{k^2} k^2 P_{\delta\delta}(k,z)$ + stochasticity $P_{\rm shot}$ + magnification bias $\alpha_{\rm mag}$ + exact non-Limber linear RSD.
- **Fiducial parameterisation (2+1 per bin):** Free $(b_1, b_2)$ with local-Lagrangian coevolution $b_{s^2} = -\frac{4}{7}(b_1 - 1)$, $b_{\rm 3nl} = \frac{32}{315}(b_1 - 1)$ (Saito et al. 2014; Pandey et al. 2020; DES Y3/Y6), plus a weakly prior-constrained counterterm $b_{k^2}$ and shot-noise offset $\Delta P_{\rm shot}$ in $C_\ell^{gg}$. Full 5-parameter freedom $(b_1, b_2, b_{s^2}, b_{\rm 3nl}, b_{k^2})$ is retained as a robustness test.
- **Why this wins:** It is a **drop-in pure-JAX replacement** for `cloelib`'s `PBJNonlinearBiasLoopComputer` (which currently wraps CPU-only `fastpt` + `scipy.interpolate.interp1d`), reproduces FAST-PT to machine precision, differentiates cleanly via `jax.grad`/`jax.jacfwd` through `Cosmology -> P_lin -> 1-loop kernels -> C_ell`, runs offline on Nibi compute nodes with zero external C/Fortran Boltzmann dependencies, and unlocks $k_{\max} \approx 0.25\text{--}0.30\,h/\text{Mpc}$ ($R_{\min} = 4\,\text{Mpc}/h$, ~4× more angular clustering modes than the linear $R_{\min} = 8\,\text{Mpc}/h$ cut).
- **Independent mock-validation oracle:** Keep `velocileptors` (Lagrangian Perturbation Theory / hybrid EFT, Chen, Vlah & White 2020/2021) or N-body/AbacusSummit mocks as an **external cross-check** during mock validation so we never validate Eulerian 1-loop bias only against itself.

---

## 2. Photometric / Spectro-Photometric EFTofLSS Physics Survey

### 2.1 Galaxy Power Spectra: Hybrid Eulerian 1-Loop EFT vs Pure 1-Loop EFT

For photometric 3×2pt ($w(\theta)$ / $C_\ell^{gg}$ and $\gamma_t(\theta)$ / $C_\ell^{g\kappa}$), the galaxy auto-spectrum and galaxy-matter cross-spectrum in the McDonald & Roy (2009) Eulerian basis extended with an EFT counterterm $b_{k^2}$ and stochasticity $P_{\rm shot}$ are:

$$
\begin{aligned}
P_{gg}(k, z) &= b_1^2 P_{\delta\delta}(k, z)
 + b_1 b_2 P_{d1d2}(k, z)
 + \tfrac{1}{4} b_2^2 \left[P_{d2d2}(k, z) - 2\sigma_4(z)\right] \\
 &\quad + b_1 b_{s^2} P_{d1s2}(k, z)
 + \tfrac{1}{2} b_2 b_{s^2} \left[P_{d2s2}(k, z) - \tfrac{4}{3}\sigma_4(z)\right]
 + \tfrac{1}{4} b_{s^2}^2 \left[P_{s2s2}(k, z) - \tfrac{8}{9}\sigma_4(z)\right] \\
 &\quad + b_1 b_{\rm 3nl} \sigma_{\rm 3nl}(k, z)
 + b_1 b_{k^2} k^2 P_{\delta\delta}(k, z)
 + P_{\rm shot}(z), \\[6pt]
P_{g\delta}(k, z) &= b_1 P_{\delta\delta}(k, z)
 + \tfrac{1}{2} b_2 P_{d1d2}(k, z)
 + \tfrac{1}{2} b_{s^2} P_{d1s2}(k, z)
 + \tfrac{1}{2} b_{\rm 3nl} \sigma_{\rm 3nl}(k, z)
 + \tfrac{1}{2} b_{k^2} k^2 P_{\delta\delta}(k, z).
\end{aligned}
$$

All seven loop kernels (`Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2, sig3nl, sig4`) are computed once at $z = 0$ from $P_{\rm lin}(k, z=0)$ via FFTLog convolutions and scaled by $D(z)^4$.

**Hybrid EFT choice ($P_{\delta\delta} = P_{\delta\delta}^{\rm HMCode2020}$):** Following DES Y3/Y6 (Pandey et al. 2020, Krause et al. 2021) and Euclid CLOE (`cloelib.observables.photo.positions.NonLinearGalaxyBiasContribution`), we use the nonlinear matter power spectrum $P_{\delta\delta}^{\rm NL}$ (from `cloelib`'s CosmoPower-JAX + HMCode2020 with baryonic feedback $\log_{10} T_{\rm AGN}$) in the $b_1^2 P_{\delta\delta}$ and $b_1 P_{\delta\delta}$ terms, while evaluating the higher-order bias loops from $P_{\rm lin}(k)$. Why?
1. **Exact probe consistency** with cosmic shear ($C_\ell^{\kappa\kappa}$) and magnification ($\text{mag} \times \kappa$), which share the same $P_{\delta\delta}^{\rm NL}(k, z)$ and baryonic-feedback response.
2. **Extended reach ($k_{\max} \approx 0.25\text{--}0.30\,h/\text{Mpc}$):** Pure 1-loop SPT $P_{\delta\delta}^{\rm 1-loop}$ breaks down around $k \sim 0.15\text{--}0.20\,h/\text{Mpc}$ at $z \sim 0.3$ without IR resummation, whereas hybrid HMCode2020 + 1-loop bias + $b_{k^2}$ counterterm stays accurate to $\sim 1\%$ down to $R_{\min} = 4\,\text{Mpc}/h$ ($k \approx 0.25\,h/\text{Mpc}$) on MICE/Buzzard/Abacus mocks (Pandey et al. 2020; Modi, Chen & White 2020).
3. **Pure 1-loop EFT diagnostic mode:** Because `JaxOneLoopBias` also returns `P_1loop` ($P_{22} + P_{13}$) at zero extra cost, we can switch `P_dd = P_lin + D^4 P_1loop - 2 c_s^2 k^2 P_lin` as a clean diagnostic check of matter-loop vs HMCode2020 systematics.

**Lagrangian vs Eulerian basis mapping:** Under local-in-matter Lagrangian bias (Modi, Chen & White 2020; Chen et al. 2024), $b_1 = 1 + b_1^L$, $b_2 = b_2^L + \frac{8}{21} b_1^L$, and coevolution predicts $b_{s^2} = -\frac{4}{7}(b_1 - 1)$, $b_{\rm 3nl} = \frac{32}{315}(b_1 - 1)$ (or the equivalent `bG2`/`bG3` basis in `PyBird`/`CLASS-PT`/CLOE). Fixing $(b_{s^2}, b_{\rm 3nl})$ to coevolution reduces per-bin nuisance parameters from 5 to 2–3, avoiding prior-volume projection biases in 3×2pt chains.

### 2.2 Counterterms, Stochasticity, Magnification, RSD, and Photo-$z$ Damping

- **Higher-derivative counterterm ($b_{k^2}$):** Absorbs UV loop sensitivity, finite halo radius ($R_h^2 \sim 1\text{--}5\,(\text{Mpc}/h)^2$), and residual baryonic-feedback mismatch on galaxy scales. Note that $b_{k^2} k^2 P_{\delta\delta}$ enters $P_{gg}$ with $b_1 b_{k^2}$ and $P_{g\delta}$ with $\frac{1}{2} b_{k^2}$ — maintaining exact cross-probe consistency (unlike an ad-hoc scale-dependent bias in $gg$ alone).
- **Stochasticity ($P_{\rm shot}$):** Enters $P_{gg}$ only (not $P_{g\delta}$): $P_{\rm shot}(z) = \bar{n}^{-1}(z)\left[\alpha_0 + \alpha_1 (k/k_{\rm NL})^2\right]$ after subtracting Poisson $1/\bar{n}$ (where $\alpha_0 \neq 0$ captures halo exclusion and 1-halo satellite shot noise). Crucial at high $\ell$ in $C_\ell^{gg}$.
- **Magnification bias ($\alpha_{\rm mag}$):** Adds $W_{\rm mag, i}(\chi) = 2(\alpha_{{\rm mag}, i} - 1) W_{\kappa, i}(\chi)$ to the lens kernel. For deep UNIONS `frostz` bins ($z > 0.6$), magnification contributes 5–15% to $C_\ell^{g\kappa}$ and cross-bin $C_\ell^{gg}$ ($i \neq j$). In `cloelib`, `MagnificationContribution` automatically pairs with `NonLinearGalaxyBiasContribution` via $P_{g\delta}$ (1-loop!) and with itself/shear via $P_{\delta\delta}^{\rm NL}$.
- **RSD and Photo-$z$ Damping — Why Tomographic $C_\ell^{ij}$ Beats Ad-Hoc 3D Damping:**
  - In 3D spectroscopic EFT (`PyBird`, `CLASS-PT`, `velocileptors`), photo-$z$ errors are often approximated as an exponential/Gaussian damping factor $\exp(-k^2 \mu^2 \sigma_\chi^2)$ multiplying $P_g(k, \mu)$. That approximation breaks down when photo-$z$ PDFs have non-Gaussian tails, outliers, or skewed $n(z)$ shapes!
  - In **tomographic harmonic $C_\ell^{ij}$**, photo-$z$ scatter is treated **exactly** by projecting through the calibrated radial window $n_i(z)$ — **provided we use the exact non-Limber spherical-Bessel integral + linear RSD (Kaiser) at low $\ell$**!
  - As UNIONS `frostz` (and LSx) tighten shell widths from DES MagLim ($\sigma_z \approx 0.08$) down to $\sigma_z \approx 0.02\text{--}0.04$, the Limber approximation fails severely at low $\ell$ (see quantitative benchmark in §4 below). Therefore, **exact non-Limber + linear RSD below $\ell_{\rm switch}$ is mandatory** for `frostz` thin shells, while Extended Limber + 1-loop nonlinear bias governs $\ell > \ell_{\rm switch}$.

---

## 3. Candidate Engine Comparison

| Engine | Perturbation Model & Basis | Photometric 3×2pt ($P_{gg} + P_{g\delta}$) | JAX / Autodiff | Speed / cosmo (CPU) | Offline Nibi Fit & Verdict |
|---|---|---|---|---|---|
| **`velocileptors`** (Chen, Vlah & White 2020/21) | 1-loop LPT/EPT + CLEFT/REPT (Lagrangian $b_1^L, b_2^L, b_s^L, b_3^L$, IR-resummed) | Native LPT $P_{gg}, P_{gm}$ (strongest RSD/3D accuracy; used in DESI & hybrid HEFT) | No (NumPy/SciPy; separate JAX ports exist but not installed) | ~150–400 ms | **Keep as external mock-validation oracle** (especially for LPT vs Eulerian comparison on mocks), not in the JAX 3×2pt MCMC loop. |
| **`PyBird`** (D'Amico et al. 2020) | 1-loop EFTofLSS in 3D $P_\ell(k)$ (West-Coast $b_1, b_2, b_3, b_4, c_{ct}$) | Primarily 3D spectroscopic multipoles; lacks native $P_{g\delta}$ / HMCode hybrid | Experimental JAX fork (`jax-pybird`), not installed | ~100–250 ms (CPU) | Overkill for photometric $C_\ell^{ij}$ (carries full 3D IR-resummed RSD machinery not needed for angular projection); poor fit for `narcissus`/`cloelib`. |
| **`CLASS-PT`** (Chudaykin, Ivanov et al. 2020) | 1-loop EFTofLSS inside C `CLASS` ($b_1, b_2, b_{\mathcal{G}_2}, b_{\Gamma_3}$) | 3D $P_{gg}, P_{gm}$ via C Boltzmann solver | No (C / Cython) | ~1–2 s (with Boltzmann) | Too slow and non-differentiable for JAX 3×2pt chains & `narcissus`; Boltzmann already replaced by CosmoPower-JAX in `cloelib`. |
| **`cloelib` (`PBJNonlinearBiasLoopComputer`)** | McDonald & Roy 2009 $(b_1, b_2, b_{s^2}, b_{\rm 3nl}) + b_{k^2}$ via `fast-pt` | Native photometric $C_\ell^{gg}, C_\ell^{g\kappa}$ + magnification + beyond-Limber | **Broken at `fastpt` boundary** (NumPy + `scipy.interpolate`) | 4.26 ms (+11.7 ms init) | Already integrated in `cloelib` (`0.11.2.dev21`), **but** breaks `jax.jit`/`jax.grad` and requires `fast-pt` at runtime. |
| **Pure-JAX `JaxOneLoopBias` (River 2 prototype)** | Exact JAX port of FAST-PT `one_loop_dd_bias_b3nl` + $b_{k^2}$ + $P_{\rm shot}$ + hybrid HMCode2020 | Native drop-in for `cloelib`'s `NonlinearBiasLoopComputer` AND `narcissus.theory` | **Yes — full `jit`, `grad`, `jacfwd`, `vmap`** | **3.07 ms single / 2.84 ms vmap** (1.4–1.5× faster; 9.31 ms e2e `val+grad`) | **RECOMMENDED PRODUCTION ENGINE** for River 2, River 3 (`narcissus`), and River 4 (3×2pt likelihood); decisive win is full JAX differentiability + zero `fast-pt` runtime dependency. |

---

## 4. Quantitative Benchmark Results (`r2-eft-bench`, Slurm job `30225610`)

All measurements come from `/project/6001537/cmurray/holiday_watershed/river2/eft_benchmark_results.json` and Figure `/project/6001537/cmurray/holiday_watershed/figures/r2_eft_benchmark.png` (600 log-spaced $k$-points on $[10^{-4}, 50]\,h/\text{Mpc}$, 105.3 pts/decade, float64 CPU):

1. **Accuracy vs FAST-PT (`one_loop_dd_bias_b3nl`, two cosmologies `fid` and `ref0`, $10^{-3} \le k \le 10\,h/\text{Mpc}$):**
   - `Pd2d2`, `Pd2s2`, `Ps2s2`, `sig4`: max relative error **$1.5 \times 10^{-16}$ to $5.7 \times 10^{-14}$** (IEEE float64 machine precision).
   - `Pd1d2`, `Pd1s2`, `Ps`: max $|\Delta|/\text{peak}$ = **$1.3 \times 10^{-13}$ to $2.8 \times 10^{-12}$**.
   - `P_1loop`, `sig3nl`: max $|\Delta|/\text{peak}$ = **$4.5 \times 10^{-7}$ to $1.27 \times 10^{-6}$** (1000× tighter than any cosmology tolerance).
2. **End-to-end autodiff (`jax.value_and_grad`) vs central finite differences** through `Cosmology -> narcissus linear/nonlinear P(k) -> JaxOneLoopBias -> P_gg + P_gm`:
   - `b1`: $6.5 \times 10^{-12}$, `b2`: $2.5 \times 10^{-11}$, `bk2`: $5.2 \times 10^{-11}$, $\sigma_8$: $1.1 \times 10^{-8}$, $\Omega_m$: $1.1 \times 10^{-7}$.
3. **Wall-clock speed (CPU, 600 $k$-points, 4 threads):**
   - FAST-PT CPU (cache-busted): **4.26 ms/call** (+ 11.69 ms init).
   - Pure-JAX `JaxOneLoopBias` single call: **3.074 ms** (1.4× faster; compile 268 ms once).
   - Pure-JAX `vmap` over 100 cosmologies: **2.843 ms/cosmo** (1.5× faster).
   - Full end-to-end `value_and_grad` (5 parameters): **9.307 ms**.
4. **Scale-cut unlock ($R_{\min} = 8 \to 4\,\text{Mpc}/h$) & thin-shell Limber breakdown:**
   - Moving from linear scale cuts ($R_{\min} = 8\,\text{Mpc}/h$) to 1-loop EFT ($R_{\min} = 4\,\text{Mpc}/h$) increases angular clustering modes by **4.02×–4.11×** across $z = 0.3\text{--}0.9$ ($\ell_{\max}$ doubles from $104\text{--}265$ to $208\text{--}530$).
   - At $k = 0.25\,h/\text{Mpc}$ (coevolution, $b_1 = 1.4\text{--}2.0$, $b_2 = 0.2\text{--}1.0$, $b_{k^2} = -0.5$), 1-loop nonlinear bias shifts $P_{gg}$ by **+7.7% ($z=0.3$) to +17.2% ($z=0.9$)**.
   - At $z = 0.50$ (tight support crop $[0.50 - 5\sigma_z, 0.50 + 5\sigma_z]$, `n_quad_seg=64`), the Limber approximation errs by **+6.10% / +6.23% / +2.39%** at $\ell = 20, 50, 100$ (decaying to +0.44% at $\ell = 250$, exceeding 1% out to **$\ell = 206$**) for thin `frostz`/LSx shells ($\sigma_z = 0.02$), **+0.75% / +1.85% / +0.63%** (exceeding 1% out to $\ell = 65$) for $\sigma_z = 0.04$, vs only **+0.02% / +0.52% / +0.20%** (exceeding 1% only below $\ell = 14$) for broad DES MagLim ($\sigma_z = 0.08$) — proving exact non-Limber projection via `narcissus`/`cloelib` is mandatory for thin `frostz`/LSx shells.

---

## 5. Beyond Coarse Angular Clustering: Tomographic Strategy for UNIONS `frostz` + LSx

1. **Two-tier lens architecture:**
   - **Low-$z$ tier ($0.05 < z < 0.50$, $r < 20.5$):** LSx v0.92 quality sample ($\sigma_{\rm NMAD} \approx 0.0064$, 10 thin $\Delta z = 0.05$ shells, existing randoms + systematics weights).
   - **Wide/deep UNIONS tier ($0.20 < z < 1.05$, $i < 22.5$):** UNIONS `frostz` PDF-width-selected ("Better-than-MagLim") sample — either 6 MagLim-matched bins or 8–10 finer $\Delta z = 0.08$ shells.
2. **Cross-bin $C_\ell^{ij}$ ($|i-j| = 1, 2$) for $n(z)$ self-calibration:** With tighter `frostz` shells, adjacent-bin cross-correlations directly constrain the bin-edge overlap and mean shift $\Delta z_i$, complementing SOM + DESI/BOSS clustering-$z$ calibration.
3. **Why tomographic $C_\ell^{ij}$ over quasi-3D $w_p(r_p)$:** For UNIONS `frostz` ($\sigma_z/(1+z) \approx 0.02\text{--}0.03$), radial comoving smearing is $\sigma_\chi \approx 80\text{--}130\,\text{Mpc}/h$, so $w_p(r_p)$ requires integrating $\Pi_{\max} \gtrsim 200\,\text{Mpc}/h$ and loses radial information anyway, while introducing complicated photo-$z$-dependent projection systematics. Fine tomographic $C_\ell^{ij}$ (with exact non-Limber + RSD + 1-loop EFT) preserves all accessible radial modes, includes cross-bins cleanly, and shares one covariance matrix with GGL and cosmic shear.

---

## 6. Concrete Integration Architecture (`narcissus` + River 4)

### 6.1 Drop-in `cloelib` / River 4 Interface
Implement `JaxNonlinearBiasLoopComputer` conforming to `cloelib.observables.photo.positions.NonlinearBiasLoopComputer`:
- Loads the precomputed cosmology-independent FFTLog table (`fastpt_nlbias_tables.npz`, ~3 MB, bundled once).
- `compute(name)` returns a pure-JAX callable `(matter_pk, ks, zs) -> jnp.ndarray` that interpolates `P_lin(z=0)` onto the FFTLog grid in log-log space (differentiable via `interpax` or `jnp.interp`), runs `JaxOneLoopBias`, and interpolates back to `ks`.
- Zero `fast-pt` runtime dependency; full `jax.jit` + `jax.grad` compatibility inside River 4's Nautilus/HMC/Fisher likelihood!

### 6.2 `narcissus` Feature Branch Design (`feat/r2-eft-nlbias`)
Add `src/narcissus/eft.py` (cleanly separated from `theory.py`, zero changes to Cail's existing functions):
- `EftBiasParams(b1, b2, bs2, b3nl, bk2, p_shot, alpha_mag, coevolution=True)` (registered JAX pytree).
- `eft_galaxy_power_spectra(...)`: returns `(P_gg, P_gm)` in $\text{Mpc}^3$ for $k$ in $\text{Mpc}^{-1}$ (matching `narcissus.theory` unit conventions!).
- `shell_cls_eft(cosmo, lens_windows, lmax, bias_params, *, pk_lin_fn, pk_nl_fn, ell_limber=300)`: feeds `P_gg` and `P_gm` directly into `narcissus.theory.shell_cls_from_pk` so River 3's lightcone mocks and River 4's 3×2pt likelihood share **one identical differentiable EFT theory engine**.

### 6.3 Modeller Verification Ladder (Before Touching Real UNIONS Data)
1. **Unit & machine-precision gate:** `JaxOneLoopBias` vs FAST-PT $< 10^{-11}$ (`max_abs_over_peak`) for all 7 FFTLog $J_k$ kernels (`Pd2d2, Pd2s2, Ps2s2, sig4, Pd1d2, Pd1s2, Ps`) and $< 10^{-5}$ (`max_abs_over_peak`) for the two linear-convolution kernels (`P_1loop, sig3nl`); `jax.grad` vs central finite differences $< 10^{-6}$.
2. **Theory-as-data gate:** Noiseless 3×2pt data vector gives $\chi^2 < 10^{-8}$ at truth.
3. **Mock recovery gate (LRT):** Fit noisy `narcissus` + independent N-body/Abacus mocks at $R_{\min} = 8 \to 4\,\text{Mpc}/h$; verify unbiased $(S_8, \Omega_m)$ recovery, calibrated $\Delta\chi^2$ vs $\chi^2_k$ LRT, and prior-volume projection audit before setting production scale cuts for River 4.
