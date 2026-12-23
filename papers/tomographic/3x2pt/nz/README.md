# Joint 3×2pt Redshift Calibration (`papers/tomographic/3x2pt/nz`)

Catalogue-agnostic joint SOM + DESI DR1 clustering-redshift ($w_{ur}$) calibration
for UNIONS 3×2pt sources and LSx lenses, producing calibrated $n(z)$ curves,
shift/width priors ($\Delta z_i, \sigma_{z,i}$), and correlated joint realisations
ready for `sp_validation.cloe`.

## Scope

This package belongs to the UNIONS × LSx 3×2pt analysis (`papers/tomographic/3x2pt/`).
It builds on `sp_validation.nz.calibration` and `sp_validation.nz.ensemble` without
modifying the core cosmic-shear calibration modules in `src/sp_validation/nz/`.

## Quick Start

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("papers/tomographic/3x2pt").resolve()))
import nz

result = nz.run_joint_nz_calibration(
    sources=source_dict_or_npz,
    calibrators=calibrator_dict_or_npz,
    lenses=lens_dict_or_npz,
    references=[bgs_ref, lrg_ref, elg_ref, qso_ref],
    config=nz.JointNzConfig(),
    outdir="outputs/joint_nz",
)
```

## Input Schema

Each input accepts a dataclass (`SourceCatalog`, `SpecCalibratorCatalog`, `LensCatalog`,
`ReferenceTracer`), a plain Python `dict`, or a path to an `.npz` file:

- **`sources`**: `ra`, `dec`, `w`, `photoz` (or `z_phot` / `Z_B`), and `mag` `(N, 5|6)` or
  `mag_u`, `mag_g`, `mag_r`, `mag_i`, `mag_z` (+ optional `mag_z2`); optional `mag_err` /
  `err_u..z`, `bin` (1-based), `mag_c` (or `mag_alpha`), `split_labels`, `randoms`.
- **`calibrators`**: `z` (or `z_spec`/`z_true`), `photoz` (or `z_phot`/`Z_B`), `mag` `(M, 5|6)`
  or `mag_u..z`; optional `survey`, `w`, `ra`, `dec`.
- **`lenses`**: `ra`, `dec`, `w`, `z_phot` (or `z_est`), `bin` (1-based) or `shell` or
  `bin_edges`; optional `z16`/`z84` (or `sigma_z`), `region`, `mag_c` (or `mag_alpha`),
  `bias_prior`, `randoms`.
- **`references`**: list of tracer dicts `{name, ra, dec, z, w, ran_ra, ran_dec, ran_z, ran_w, z_edges}`
  plus optional `nominal_range` and `mag_c` (or `mag_alpha`).

## Method Summary

1. **Source SOM (`som.py`)**: quantile tomographic binning in `photoz`, batch SOM + Ward
   grouping, gold QC, occupancy/noise diagnostics, and correlated multi-bin realisations
   propagating shot noise, calibration-field LSS density variance, zero points, `z2` offset,
   spec-$z$ failures, gold-QC threshold variation, and spectroscopic selection shift.
2. **Joint Clustering Redshifts (`clustering.py`)**: multi-scale TreeCorr pair counting
   (`0.45–16.67` Mpc/$h$ in 18 log bins with exact sub-edges at `0.45, 1.5, 5.0, 16.67` Mpc/$h$)
   for all lens bins and source bins on shared k-means spatial patches, using exact
   delete-one-patch pair-count jackknife (`extract_jackknife_counts`), active-patch Hartlap
   precision, optional per-tracer `tracer_annuli` overrides (e.g. placing DESI ELGs outside the
   `1.48′` LRG-on-ELG fiber-assignment patrol radius), Landy–Szalay when unknown randoms exist
   (reusing shared random–reference counts across bins), and Davis–Peebles otherwise. Forward
   model includes exact nonlinear Limber dark-matter kernels and exact angular-scale
   magnification operators $(M_{r\to u}, M_{u\to r}, M_{\kappa\kappa})$.
3. **Combination & CLOE Export (`combine.py`)**: analytic marginalisation over bias amplitude
   $b_0$, grid marginalisation over smooth bias evolution $b_u(z) \propto [(1+z)/(1+z_p)]^\alpha$,
   whose slope for source bins is informed by the amplitudes of the other bins
   (`source_bias = "shared"`; `"per_bin"` fits each bin's slope alone),
   independent 9-node Gauss–Hermite product quadrature over $(c_u, c_r)$ magnification
   response uncertainties, exact two-step adaptive importance sampling (`adaptive_shift_stretch_wz`)
   for lens and template-conditioned clustering-only posteriors around explicit `fiducial_nz`
   (with the internal shift prior deconvolved before Gaussian fusion and cross-bin correlation
   propagation), cross-bin jackknife covariance propagation across all lens and source bins,
   and Gaussian-copula correlated joint realisations ordered `[g0..g_{Nl-1}, l0..l_{Ns-1}]`.
   Exports `nz_sources.txt`, `nz_lenses.txt`, `realisations_joint.npz`, and `priors.json`.
4. **Modes for the likelihood (`modes.py`)**: compresses the joint realisations to the few
   directions that move the 3×2pt data vector (DES Y6's method, arXiv:2506.00758), with the
   Fisher matrix taken from `sp_validation.cloe` by automatic differentiation, and writes the
   file `sp_validation.cloe.systematics.NzModes` reads, with the shear biases in the same
   Gaussian prior. On DES Y6's released source realisations, seven modes give the
   covariance their n(z) modes induce on the data vector to 3%.
