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
  `w` is the weight each galaxy has in the measured shear: the shear weight times the response
  of its colour cell, so that $n(z)$ is weighted as the shear is.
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
3. **Combination & CLOE export (`combine.py`, `posterior.py`)**: the prior on a source bin's
   core is the Gaussian with the mean and covariance of the SOM realisations, and the
   clustering conditions it exactly; a lens bin's core is a shift and stretch of its photo-z
   stack. The bias amplitude and its slope in $b_u(z) \propto [(1+z)/(1+z_p)]^\alpha$ are
   integrated on a grid; for source bins their prior comes from the amplitudes of the other
   bins (`source_bias = "shared"`; `"per_bin"` fits each bin alone). With
   `CombineConfig(outliers=OutlierPrior())` each bin may also hold **outlier populations**,
   broad triangles at redshifts outside its core that the fit sees in every reference slice;
   `priors.json` then reports the signal to noise, probability and fraction of each. This is
   a sensitivity test and is off by default: on full simulated skies DESI clustering does
   not detect 5 to 7% of outliers in a source bin, and marginalizing over them multiplies
   the scatter n(z) puts in $S_8$ by up to six. Magnification responses are sampled
   from their priors, clustering covariance is propagated across all bins, and correlated
   joint realisations are ordered `[g0..g_{Nl-1}, l0..l_{Ns-1}]`. Exports `nz_sources.txt`,
   `nz_lenses.txt`, `realisations_joint.npz` and `priors.json`.
   The source prior also holds the structure of the calibrating field
   (`field_structure.py`), which the SOM groups cannot cancel within their own width: on the
   real data it improves the evidence by $e^{10}$ and takes source bin 3 from $\chi^2$ 48 to
   18 for 17. The source fits leave out DESI's ELGs, which lose fibers to LRGs at every
   scale used.
4. **Lens errors (`lens_error.py`)**: `write_modes.py` adds a scatter of 0.003 to each lens
   mean and 4% to each lens width, the size of the misses on a simulated sky with photo-z as
   good as LSx's. `--no-lens-error` skips it.
5. **Source bias (`source_bias.py`)**: clustering measures $n(z)$ times galaxy bias, and the
   fit gives the bias a power law. `write_modes.py` lets each source bin's bias leave it
   smoothly by 17%, which moves the mean of source bin 4 by 0.012. `--no-bias-bend` skips it.
6. **Other fields (`other_fields.py`)**: the calibrating spectra come from EGS alone.
   `write_modes.py` conditions each source bin on redshifts of its own galaxies in GOODS-N
   (3D-HST) and in 4.8 deg² of ELAIS-N1 (from COSMOS, through CLAUDS and HSC colors), with
   the noise of galaxy numbers and of each field's structure (`fields/*.json`). The scatter
   n(z) puts in $S_8$ falls from $0.29$ to $0.15\sigma$ with ELAIS-N1.
   `--no-other-fields` skips it.
7. **High-redshift tail (`tail.py`)**: `write_modes.py` gives each source bin its share of
   galaxies above $z=1.5$ (2 to 3%), measured on our own sources with 3D-HST redshifts in
   GOODS-N and EGS. Optical calibrating spectra hold too few of them, and leaving them out
   biases $S_8$ by $+0.18\sigma$. `--no-high-z-tail` skips it.
8. **Modes for the likelihood (`modes.py`, `write_modes.py`)**: compresses the joint
   realisations to the few directions that move the 3×2pt data vector (DES Y6's method,
   arXiv:2506.00758, through `sp_validation.nz.modes`), with the Fisher matrix taken from
   `sp_validation.cloe` by automatic differentiation and marginalized over lens bias. On DES Y6's released source
   realisations, seven modes give the covariance their n(z) modes induce on the data vector
   to 3%. From a calibration's output,

   ```bash
   python -m nz.write_modes config/unions_v2_lsx.yaml data.sacc realisations_joint.npz OUT
   ```

   writes `nz_lens.txt` and `nz_source.txt` (the recipe's `lenses.nz`, `sources.nz`) and
   `nz_modes.npz` (its `probe.nz_modes`, in place of the `delta_z` priors).
