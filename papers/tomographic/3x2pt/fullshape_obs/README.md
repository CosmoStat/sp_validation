# `fullshape_obs`: Observational 3D Full-Shape Galaxy Clustering Pipeline

Modular observational pipeline for 3D redshift-space galaxy clustering on **LSx v0.92**
(Legacy Surveys × SPHEREx) and general spectrophotometric / high-$z$ `frostz`
($\sigma_{\text{NMAD}} \sim 0.01$) catalogues.

All cosmological inference ($f$, $f\sigma_8$, $\alpha_\parallel$, $\alpha_\perp$, $\Omega_m$, $\sigma_8$)
is **strictly blinded** by construction: this module produces validated 3D data vectors,
exact survey window matrices, systematics weights & null tests, and truth-calibrated
radial smearing diagnostics.

## Pipeline Stages

1. **`prep.py`** — Streams LSx v0.92 release parquet (`--mode lsx`) or any generic
   `(ra, dec, z, w, region, sigma_z)` catalogue (`--mode generic`, ready for the high-$z$
   `frostz` sample) into compact per-slice `.npz` files plus `ran.npz` and `truth_matched.npz`.
2. **`systematics.py`** — Evaluates 1D overdensity trends against all 8 NSIDE-256
   systematics maps (`galdepth_g/r/z`, `psfsize_r`, `ebv`, `stardens`, `spx_nobs`, `spx_zodi`)
   and derives 5-fold spatially cross-validated (NSIDE=8 block-grouped) ridge weights `w_cv`.
3. **`measure.py`** — Measures per-slice:
   - 3D Yamamoto FKP $P_0(k), P_2(k), P_4(k)$ via `pypower` (TSC + interlacing),
     cross-checked against `narcissus.fullshape.estimators.power_spectrum_multipoles`.
   - Configuration-space $\xi_0(s), \xi_2(s), \xi_4(s)$ and projected $w_p(r_p)$ via
     `pycorr` (`Corrfunc` engine, Landy-Szalay + 60-patch KMeans jackknife covariance).
   - Exact survey window multipoles $Q_\ell(s)$ ($\ell = 0, 2, 4, 6, 8$) from two-tier
     random-random pair counts, plus an explicit `narcissus.fullshape.window.WindowMatrix`
     $W_{\ell\ell'}(k_{\text{out}}, k_{\text{in}})$ saved in `window_<slice>.npz`.
4. **`null_tests.py`** — Runs disjoint-sky null tests on $P_\ell(k)$ and $\xi_\ell(s)$:
   - North (`DR9N`) vs South (`DR10S`)
   - Optical depth (`galdepth_r`) deep vs shallow median split
   - SPHEREx coverage (`spx_nobs`) deep vs shallow median split
5. **`radial_smearing.py`** — Calibrates the empirical photo-$z$ radial error kernel
   $p(\Delta\chi)$ and Fourier damping $D_{\text{emp}}(k_\parallel)$ from 5.37M spectroscopic
   matches, comparing observed $P_2(k)/P_0(k)$ and $\xi(r_p, \pi)$ against the truth kernel
   across a blinded $\beta \in [0.25, 0.55]$ envelope to flag excess radial damping or
   low-$z$ anomalies.
6. **`figures.py`** — Generates publication-grade diagnostic figures for all stages.

## Reproducing on Nibi

```bash
SLURM_DIR=fullshape_obs/slurm
J1=$(~/bin/sbatch-fair --parsable "$SLURM_DIR/job1_prep_sys.sbatch")
J2=$(~/bin/sbatch-fair --parsable --dependency=afterok:$J1 "$SLURM_DIR/job2_measure.sbatch")
J3=$(~/bin/sbatch-fair --parsable --dependency=afterok:$J1 "$SLURM_DIR/job3_null_tests.sbatch")
J4=$(~/bin/sbatch-fair --parsable --dependency=afterok:$J2:$J3 "$SLURM_DIR/job4_smear_figs.sbatch")
```

## Loading Outputs in `narcissus.fullshape`

```python
import numpy as np
from narcissus.fullshape.window import WindowMatrix

pk = np.load("/project/6001537/cmurray/lsx_3d_fullshape/products/meas/pk_z1_mid_r2.npz")
win = np.load("/project/6001537/cmurray/lsx_3d_fullshape/products/meas/window_z1_mid.npz")
W = WindowMatrix(
    matrix=win["wmat_matrix"],
    k_out=win["wmat_k_out"],
    k_in=win["wmat_k_in"],
    ells_out=tuple(win["wmat_ells_out"].tolist()),
    ells_in=tuple(win["wmat_ells_in"].tolist()),
    wa_orders_in=(0, 0, 0),
    w_k0=win["wmat_w_k0"] if win["wmat_w_k0"].size else None,
)
```
